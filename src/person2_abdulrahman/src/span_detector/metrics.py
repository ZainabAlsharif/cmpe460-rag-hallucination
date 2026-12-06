"""Positive-class micro metrics at response, token, character and exact span levels."""
import numpy as np


def scores(tp, fp, fn):
    p = tp/(tp+fp) if tp+fp else 0.
    r = tp/(tp+fn) if tp+fn else 0.
    return {'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0.}


def merge(spans, text=None):
    out = []
    for a,b in sorted(spans):
        if out and (a<=out[-1][1] or (text is not None and not text[out[-1][1]:a].strip())):
            out[-1] = (out[-1][0],max(b,out[-1][1]))
        else: out.append((a,b))
    return out


def normalize_spans(spans, text):
    """Ignore only leading/trailing whitespace in each span; preserve text boundaries."""
    normalized = []
    for a, b in spans:
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b-1].isspace():
            b -= 1
        if a < b:
            normalized.append((a, b))
    return merge(normalized, text)


def span_counts(gold_spans, pred_spans):
    gs, ps = set(gold_spans), set(pred_spans)
    return [len(gs & ps), len(ps - gs), len(gs - ps)]


def evaluate_predictions(records, threshold):
    e = np.zeros(4,dtype=np.int64); t = np.zeros(4,dtype=np.int64)
    c = np.zeros(3,dtype=np.int64); s = np.zeros(3,dtype=np.int64)
    normalized = np.zeros(3,dtype=np.int64); aligned = np.zeros(3,dtype=np.int64)
    for row, probs in records:
        gold = np.array(row['answer_labels']); valid = gold!=-100
        pred = np.asarray(probs)>=threshold
        g = bool(row['spans']); p = bool(np.any(pred & valid))
        e += [p and g,p and not g,not p and g,not p and not g]
        t += [np.sum(pred & (gold==1)),np.sum(pred & (gold==0)),
              np.sum(~pred & (gold==1)),np.sum(~pred & (gold==0))]
        gold_spans = merge(row['spans'])
        # Merge adjacent positive token offsets (including intervening whitespace).
        ps = merge([tuple(offset) for offset,flag,v in zip(row['answer_offsets'],pred,valid) if flag and v], row['answer'])
        gc = {i for a,b in gold_spans for i in range(a,b)}
        pc = {i for a,b in ps for i in range(a,b)}
        c += [len(gc&pc),len(pc-gc),len(gc-pc)]
        s += span_counts(gold_spans, ps)
        normalized += span_counts(normalize_spans(gold_spans, row['answer']),
                                  normalize_spans(ps, row['answer']))
        # Compare exact boundaries in the representable token-offset space.
        # This is deliberately a separate metric, not original character exact-match.
        aligned_gold = merge([tuple(offset) for offset, label in zip(row['answer_offsets'], gold)
                              if label == 1], row['answer'])
        aligned += span_counts(aligned_gold, ps)
    result = {}
    for name, counts in [('example',e),('token',t),('character',c),('exact_span',s),('whitespace_normalized_span',normalized),('token_aligned_span',aligned)]:
        vals = scores(*map(int,counts[:3])); result.update({f'{name}_{k}':v for k,v in vals.items()})
        if len(counts)==4:
            result[name+'_accuracy'] = float((counts[0]+counts[3])/max(1,counts.sum()))
            result[name+'_confusion_matrix'] = [[int(counts[3]),int(counts[1])],[int(counts[2]),int(counts[0])]]
    result['character_iou'] = float(c[0]/max(1,c.sum()))
    return result
