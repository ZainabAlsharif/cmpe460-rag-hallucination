"""Calibrate a saved span classifier on validation, then optionally test once.
Place beside train_span.py. Does not retrain or overwrite the checkpoint.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.span_detector.data import load_rows, SpanDataset, Collator
from src.span_detector.model import Model
from src.span_detector.train import Trainer
from src.span_detector.metrics import evaluate_predictions


def best_threshold(prob, gold):
    """Exact F1 sweep over distinct observed scores, with higher threshold on ties."""
    prob = np.asarray(prob, dtype=np.float64)
    gold = np.asarray(gold, dtype=np.int64)
    if not len(prob) or not np.isfinite(prob).all() or not gold.sum():
        raise ValueError('Calibration requires finite scores and positive labels')
    order = np.argsort(-prob, kind='stable')
    prob, gold = prob[order], gold[order]
    ends = np.flatnonzero(np.r_[prob[1:] != prob[:-1], True])
    tp = np.cumsum(gold)[ends]
    f1 = 2 * tp / (ends + 1 + gold.sum())
    i = int(np.argmax(f1))
    return float(prob[ends[i]]), float(f1[i])


def validation_thresholds(records):
    response_p, response_g, token_p, token_g = [], [], [], []
    for row, probs in records:
        gold = np.asarray(row['answer_labels'])
        valid = gold != -100
        p = np.asarray(probs)[valid]
        response_p.append(p.max())
        response_g.append(bool(row['spans']))
        token_p.append(p)
        token_g.append(gold[valid])
    rt, _ = best_threshold(response_p, response_g)
    tt, _ = best_threshold(np.concatenate(token_p), np.concatenate(token_g))
    return rt, tt


def select_metrics(records, rt, tt):
    response = evaluate_predictions(records, rt)
    span = evaluate_predictions(records, tt)
    return {'response_threshold': rt, 'token_threshold': tt,
            **{k: v for k, v in response.items() if k.startswith('example_')},
            **{k: v for k, v in span.items() if not k.startswith('example_')}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True, type=Path)
    p.add_argument('--test', action='store_true', help='Evaluate frozen validation thresholds on held-out test')
    p.add_argument('--wandb', action='store_true', help='Log a separate calibration/evaluation run')
    cli = p.parse_args()
    cfg = json.loads((cli.run_dir / 'config.json').read_text())
    if cfg.get('limit_train') is not None or cfg.get('limit_eval') is not None:
        raise ValueError('Use an unrestricted full-training run, not a smoke test')
    old = json.loads((cli.run_dir / 'best_validation.json').read_text())
    args = SimpleNamespace(**cfg)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA not available; activate the GPU-enabled environment')
    device = torch.device('cuda')
    print('Device:', torch.cuda.get_device_name(0))
    model, tokenizer = Model.load(args.model, str(cli.run_dir / 'best'))
    model.to(device)
    trainer = Trainer(model, args, device)
    splits = load_rows(args.dataset, args.seed)
    collator = Collator(tokenizer, args.model == 'longformer')
    def predict(split):
        ds = SpanDataset(splits[split], tokenizer, args.max_length, args.context_limit, args.model)
        records = trainer.predict(DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator))
        return records, {'total': len(splits[split]), 'retained': len(ds), 'skipped': dict(ds.skipped), 'context_truncated': ds.truncated_context}
    records, stats = predict('validation')
    rt, tt = validation_thresholds(records)
    val = select_metrics(records, rt, tt)
    oracle = evaluate_predictions([(row, np.asarray(row['answer_labels']) == 1) for row, _ in records], .5)
    result = {'checkpoint_epoch': old['epoch'], 'validation_data': stats,
              'original_threshold': old['threshold'],
              'original_validation': evaluate_predictions(records, old['threshold']),
              'calibrated_validation': val,
              'gold_token_oracle': oracle}
    path = cli.run_dir / 'calibration.json'
    path.write_text(json.dumps(result, indent=2))
    print('CALIBRATION:', json.dumps(result, indent=2))
    if cli.test:
        del records
        test_records, test_stats = predict('test')
        test = {'checkpoint_epoch': old['epoch'], 'test_data': test_stats, **select_metrics(test_records, rt, tt)}
        (cli.run_dir / 'calibrated_test_metrics.json').write_text(json.dumps(test, indent=2))
        print('TEST:', json.dumps(test, indent=2))
    if cli.wandb:
        import wandb
        with wandb.init(project=cfg.get('wandb_project', 'cmpe460-rag-hallucination'),
                        entity=cfg.get('wandb_entity'),
                        name=(cfg.get('run_name') or cli.run_dir.name) + '-calibration',
                        config={'checkpoint_epoch': old['epoch'], 'response_threshold': rt,
                                'token_threshold': tt, 'model': args.model, 'dataset': args.dataset}) as run:
            run.log({f'val/{k}': v for k, v in val.items() if isinstance(v, (int, float))})
            if cli.test:
                run.log({f'test/{k}': v for k, v in test.items() if isinstance(v, (int, float))})
            run.save(str(path), base_path=str(cli.run_dir))
            if cli.test:
                run.save(str(cli.run_dir / 'calibrated_test_metrics.json'), base_path=str(cli.run_dir))


if __name__ == '__main__':
    main()
