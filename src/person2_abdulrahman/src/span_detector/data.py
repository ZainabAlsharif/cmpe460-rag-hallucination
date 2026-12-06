"""Normalize datasets and align character spans to answer tokens only."""
import hashlib
import json
import random
from collections import Counter


def load_rows(name, seed):
    from datasets import load_dataset
    dataset = load_dataset({'ragtruth': 'wandb/RAGTruth-processed',
                            'psiloqa': 's-nlp/PsiloQA'}[name])
    splits = {}
    for split, rows in dataset.items():
        if split not in ('train', 'validation', 'valid', 'dev', 'test'):
            continue
        normalized = []
        for row in rows:
            if name == 'psiloqa' and row['lang'] != 'en':
                continue
            if name == 'ragtruth':
                context, question, answer = row['context'], row['query'], row['output']
                raw = row['hallucination_labels']
                raw = json.loads(raw) if isinstance(raw, str) else raw
            else:
                context, question, answer = row['wiki_passage'], row['question'], row['llm_answer']
                raw = row['labels']
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"Missing answer: {row['id']}")
            if not isinstance(raw, list):
                raise ValueError(f"Unexpected annotation format: {row['id']}: {raw!r}")
            spans = []
            for span in raw:
                a, b = (span['start'], span['end']) if isinstance(span, dict) else span
                a, b = int(a), int(b)
                if not (0 <= a < b <= len(answer)):
                    raise ValueError(f"Invalid offsets: {row['id']}: {(a,b)} / {len(answer)}")
                spans.append((a,b))
            context = context if isinstance(context, str) else json.dumps(context, ensure_ascii=False)
            question = question or ''
            group = hashlib.sha256(context.encode()).hexdigest()
            normalized.append(dict(id=str(row['id']), context=context, question=question,
                                   answer=answer, spans=spans, group=group))
        key = 'validation' if split in ('valid','dev') else split
        splits[key] = normalized
    if 'validation' not in splits:
        groups = sorted({r['group'] for r in splits['train']})
        random.Random(seed).shuffle(groups)
        val = set(groups[:max(1, round(len(groups)*.10))])
        splits['validation'] = [r for r in splits['train'] if r['group'] in val]
        splits['train'] = [r for r in splits['train'] if r['group'] not in val]
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        overlap = {r['group'] for r in splits[a]} & {r['group'] for r in splits[b]}
        if overlap:
            print(f'WARNING: {len(overlap)} identical contexts shared by {a}/{b}; preserving official splits.')
    return splits


class SpanDataset:
    def __init__(self, rows, tokenizer, max_length, context_limit, model_type):
        self.items, self.skipped = [], Counter()
        self.truncated_context = 0
        for row in rows:
            answer = tokenizer(row['answer'], add_special_tokens=False, return_offsets_mapping=True,
                               truncation=False, verbose=False)
            # Build native pair layout: CLS prefix SEP [SEP] answer SEP.
            # Offset mapping is relative to the original answer, not the joined text.
            qids = tokenizer('Question: '+row['question']+'\nContext: ', add_special_tokens=False,
                             verbose=False)['input_ids']
            marker = tokenizer('\nAnswer: ', add_special_tokens=False)['input_ids']
            aids, offsets = answer['input_ids'], answer['offset_mapping']
            # The generic ModernBERT fast tokenizer does not reliably implement
            # build_inputs_with_special_tokens for pretokenized IDs.
            separator = [tokenizer.sep_token_id] * (2 if model_type == 'longformer' else 1)
            special_count = 2 + len(separator)
            budget = max_length - special_count - len(aids) - len(qids) - len(marker)
            # Never label a partially retained answer as a complete answer.
            if budget < 0 or not aids:
                self.skipped['answer_or_question_too_long'] += 1
                continue
            cids = tokenizer(row['context'], add_special_tokens=False, verbose=False)['input_ids']
            allowed = min(budget, context_limit) if context_limit is not None else budget
            self.truncated_context += len(cids) > allowed
            prefix = qids + cids[:allowed] + marker
            ids = [tokenizer.cls_token_id] + prefix + separator + aids + [tokenizer.sep_token_id]
            # Both specified models place the answer directly before the final separator.
            start = len(ids) - len(aids) - 1
            if ids[start:start+len(aids)] != aids or len(ids)>max_length:
                raise RuntimeError('Unexpected pair layout')
            labels = [int(any(a < end and b > begin for a,b in row['spans'])) if end > begin else -100
                      for begin,end in offsets]
            if not any(x != -100 for x in labels):
                self.skipped['no_valid_answer_tokens'] += 1
                continue
            if row['spans'] and 1 not in labels:
                self.skipped['unaligned_positive_spans'] += 1
                if self.skipped['unaligned_positive_spans'] <= 5:
                    print(f"WARNING: Skipping unaligned spans: {row['id']}")
                    print("Gold spans:", [repr(row['answer'][a:b]) for a,b in row['spans']])
                continue
            self.items.append(dict(input_ids=ids, labels=[-100]*start + labels + [-100],
                                   answer_offsets=offsets, answer_start=start, answer_labels=labels,
                                   answer=row['answer'], spans=row['spans'], id=row['id']))
        if not self.items:
            raise ValueError('No examples retained')
        print(f'Retained {len(self.items)}/{len(rows)}; context truncated {self.truncated_context}; skipped {dict(self.skipped)}')
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

    def audit(self, tokenizer, n=5):
        positives = [x for x in self.items if x['spans']]
        negatives = [x for x in self.items if not x['spans']]
        selected = (positives[:max(1,n-1)] + negatives[:1]) or self.items[:n]
        for x in selected[:n]:
            print('\nID:', x['id'], '\nGold:', [x['answer'][a:b] for a,b in x['spans']])
            print('Positive tokens:', [x['answer'][a:b] for (a,b),y in zip(x['answer_offsets'],x['answer_labels']) if y==1][:80])
            print('Answer:', x['answer'][:300])


class Collator:
    def __init__(self, tokenizer, longformer=False):
        self.pad = tokenizer.pad_token_id
        self.longformer = longformer
    def __call__(self, rows):
        import torch
        length = max(len(r['input_ids']) for r in rows)
        multiple = 512 if self.longformer else 8
        length = ((length+multiple-1)//multiple)*multiple
        def tensor(key, pad):
            return torch.tensor([r[key]+[pad]*(length-len(r[key])) for r in rows], dtype=torch.long)
        ids = tensor('input_ids',self.pad)
        mask = torch.tensor([[1]*len(r['input_ids'])+[0]*(length-len(r['input_ids'])) for r in rows])
        inputs = dict(input_ids=ids, attention_mask=mask)
        if self.longformer:
            global_mask = torch.zeros_like(mask); global_mask[:,0] = 1
            inputs['global_attention_mask'] = global_mask
        return inputs, tensor('labels',-100), rows
