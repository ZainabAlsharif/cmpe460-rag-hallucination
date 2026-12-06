"""Evaluate a frozen span detector with full vs restricted retrieved context.
Place beside train_span.py and calibrate_span.py. No training or recalibration.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader
from src.span_detector.data import load_rows, SpanDataset, Collator
from src.span_detector.model import Model
from src.span_detector.train import Trainer
from calibrate_span import select_metrics


def compare(full, short, rt, tt):
    if len(full) != len(short):
        raise ValueError('Different retained counts; resolve exclusions before comparing.')
    affected_full, affected_short = [], []
    removed = 0
    for (a, pa), (b, pb) in zip(full, short):
        for key in ('id', 'answer', 'spans', 'answer_offsets', 'answer_labels'):
            if a[key] != b[key]:
                raise ValueError(f'Unpaired or changed answer labels: {a["id"]} ({key})')
        n = a['answer_start'] - b['answer_start']
        if n < 0 or (n == 0 and a['input_ids'] != b['input_ids']):
            raise ValueError(f'Unexpected input change: {a["id"]}')
        if n > 0:
            affected_full.append((a, pa))
            affected_short.append((b, pb))
            removed += n
    def paired(a, b):
        fm = select_metrics(a, rt, tt)
        sm = select_metrics(b, rt, tt)
        return {'full_context': fm, 'restricted_context': sm,
                'delta_percentage_points': {
                    k: 100 * (sm[k] - fm[k]) for k in fm
                    if k.endswith(('_f1', '_precision', '_recall', '_accuracy', '_iou'))}}
    return {'matched_examples': len(full), 'affected_examples': len(affected_full),
            'affected_fraction': len(affected_full)/len(full),
            'mean_tokens_removed_on_affected': removed/len(affected_full) if affected_full else 0.,
            'all_examples': paired(full, short),
            'affected_only': paired(affected_full, affected_short) if affected_full else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--context-limit', type=int, default=512)
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--wandb', action='store_true')
    cli = p.parse_args()
    cfg = json.loads((cli.run_dir/'config.json').read_text())
    args = SimpleNamespace(**cfg)
    if cfg.get('limit_train') is not None or cfg.get('limit_eval') is not None:
        raise ValueError('Use a full training run, not a smoke test.')
    if cfg.get('context_limit') is not None:
        raise ValueError('Use the original full-context checkpoint, not the retrained ablation.')
    if cli.context_limit < 1:
        raise ValueError('Context limit must be positive.')
    calibration = json.loads((cli.run_dir/'calibration.json').read_text())
    best = json.loads((cli.run_dir/'best_validation.json').read_text())
    if best['epoch'] != calibration['checkpoint_epoch']:
        raise ValueError('Calibration and checkpoint epochs disagree.')
    thresholds = calibration['calibrated_validation']
    rt, tt = thresholds['response_threshold'], thresholds['token_threshold']
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required.')
    device = torch.device('cuda')
    print('Device:', torch.cuda.get_device_name(0), flush=True)
    model, tokenizer = Model.load(args.model, str(cli.run_dir/'best'))
    model.to(device)
    trainer = Trainer(model, args, device)
    rows = load_rows(args.dataset, args.seed)[cli.split]
    collator = Collator(tokenizer, args.model == 'longformer')

    def predict(limit):
        print('Evaluating context limit:', limit, flush=True)
        ds = SpanDataset(rows, tokenizer, args.max_length, limit, args.model)
        stats = dict(total=len(rows), retained=len(ds), skipped=dict(ds.skipped),
                     context_truncated=ds.truncated_context)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)
        return trainer.predict(loader), stats

    full, full_stats = predict(None)
    short, short_stats = predict(cli.context_limit)
    result = dict(model=args.model, dataset=args.dataset, split=cli.split,
                  checkpoint_epoch=best['epoch'], max_length=args.max_length,
                  context_limit=cli.context_limit, response_threshold=rt, token_threshold=tt,
                  full_data=full_stats, restricted_data=short_stats,
                  **compare(full, short, rt, tt))
    path = cli.run_dir/f'inference_ablation_context{cli.context_limit}_{cli.split}.json'
    path.write_text(json.dumps(result, indent=2))
    print('ABLATION:', json.dumps(result, indent=2))
    print('Saved:', path)
    if cli.wandb:
        import wandb
        with wandb.init(project=cfg.get('wandb_project', 'cmpe460-rag-hallucination'),
                        entity=cfg.get('wandb_entity'),
                        name=(cfg.get('run_name') or cli.run_dir.name)+f'-inference-context{cli.context_limit}-{cli.split}',
                        config={k: result[k] for k in ('model', 'dataset', 'split', 'checkpoint_epoch', 'max_length', 'context_limit', 'response_threshold', 'token_threshold')}) as run:
            log = {k: result[k] for k in ('matched_examples', 'affected_examples', 'affected_fraction', 'mean_tokens_removed_on_affected')}
            for group in ('all_examples', 'affected_only'):
                if result[group] is None:
                    continue
                for condition, metrics in result[group].items():
                    log.update({f'{group}/{condition}/{k}': v for k, v in metrics.items() if isinstance(v, (int, float))})
            run.log(log)
            run.save(str(path), base_path=str(cli.run_dir))


if __name__ == '__main__':
    main()
