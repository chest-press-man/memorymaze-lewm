#!/usr/bin/env python3
"""Compare diversity of saved 50-step latent rollouts (no GPU, no training).

Input: each directory has test.npz with arrays 'latent' [N,D], 'horizon' [N].
Run at repository root. Measurements are cross-segment, not a proof of collapse.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_split(path):
    with np.load(path, allow_pickle=False) as f:
        if not {'latent', 'horizon'}.issubset(f.files):
            raise ValueError(f'{path}: required arrays latent,horizon; available: {f.files}')
        z = np.asarray(f['latent'], dtype=np.float64)
        h = np.asarray(f['horizon']).astype(int)
        if z.ndim != 2 or h.ndim != 1 or len(z) != len(h):
            raise ValueError(f'{path}: inconsistent shapes: latent {z.shape}, horizon {h.shape}')
        if not np.isfinite(z).all():
            raise ValueError(f'{path}: nonfinite latent values')
        # Preserve segment identity for aligned sampling checks when possible.
        possible_ids = ('episode', 'segment', 'object_id', 'source_step')
        meta = {key: f[key].copy() for key in possible_ids if key in f.files}
    return z, h, meta


def pairwise_mean(z, max_pairs=4000, seed=2026):
    n = len(z)
    if n < 2:
        return float('nan')
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, size=max_pairs * 2)
    j = rng.integers(0, n - 1, size=max_pairs * 2)
    j = j + (j >= i)
    idx = slice(0, max_pairs)
    return float(np.linalg.norm(z[i[idx]] - z[j[idx]], axis=1).mean())


def metrics(z):
    n, d = z.shape
    mean = z.mean(axis=0)
    centered = z - mean
    feature_std = np.sqrt(np.mean(centered * centered, axis=0))
    norm = np.linalg.norm(z, axis=1).mean()
    if n > 1:
        # Gram matrix is faster than D-by-D covariance if few samples; here D=192.
        cov = centered.T @ centered / (n - 1)
        eig = np.linalg.eigvalsh(cov)
        eig = np.maximum(eig, 0)
        total = eig.sum()
        if total > 1e-15:
            p = eig[eig > 0] / total
            effective_rank = float(np.exp(-(p * np.log(p)).sum()))
            participation_rank = float(total**2 / (eig**2).sum())
        else:
            effective_rank = participation_rank = 0.0
    else:
        effective_rank = participation_rank = float('nan')
    return {
        'samples': int(n),
        'dimensions': int(d),
        'feature_std_mean': float(feature_std.mean()),
        'feature_std_median': float(np.median(feature_std)),
        'effective_rank': effective_rank,
        'participation_rank': participation_rank,
        'pairwise_l2': pairwise_mean(z),
        'latent_norm_mean': float(norm),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lewm', default='runs/lewm_baseline_rollout')
    p.add_argument('--belief', default='runs/rlewm_belief_ms_5_final_rollout')
    p.add_argument('--lewm-multi5', default='runs/lewm_ms_5_final_rollout')
    p.add_argument('--split', default='test', help='test by default; NOT probe_train')
    p.add_argument('--out', default='runs/latent_collapse_diagnostic')
    args = p.parse_args()
    paths = {'LeWM': args.lewm, 'BeliefMulti5': args.belief, 'LeWMMulti5': args.lewm_multi5}
    data = {}
    for model_name, folder in paths.items():
        path = Path(folder) / f'{args.split}.npz'
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}; verify rollout output folder')
        data[model_name] = load_split(path)
    horizons = sorted(set(data['LeWM'][1].tolist()))
    if horizons != list(range(51)):
        raise ValueError(f'Expected horizons 0..50, got {horizons}')
    ref_z, ref_h, ref_meta = data['LeWM']
    for name, (z, h, meta) in data.items():
        if len(z) != len(ref_z) or not np.array_equal(h, ref_h):
            raise ValueError(f'{name}: sample order or horizon mismatch; do not compare unaligned outputs')
        for key in set(ref_meta).intersection(meta):
            if not np.array_equal(meta[key], ref_meta[key]):
                raise ValueError(f'{name}: {key} differs from LeWM; sample alignment mismatch')
    rows = []
    for name, (z, h, _) in data.items():
        count_h = [int((h == k).sum()) for k in horizons]
        if len(set(count_h)) != 1:
            raise ValueError(f'{name}: unequal sample counts across horizons: {count_h}')
        h0_metrics = metrics(z[h == 0])
        for k in horizons:
            m = metrics(z[h == k])
            m.update(model=name, horizon=k)
            for metric_key in ('feature_std_mean', 'effective_rank', 'pairwise_l2'):
                baseline = h0_metrics[metric_key]
                m[metric_key + '_vs_h0'] = float(m[metric_key] / baseline) if baseline > 1e-12 else float('nan')
            rows.append(m)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fields = ['model', 'horizon', 'samples', 'dimensions', 'feature_std_mean', 'feature_std_median',
              'effective_rank', 'participation_rank', 'pairwise_l2', 'latent_norm_mean',
              'feature_std_mean_vs_h0', 'effective_rank_vs_h0', 'pairwise_l2_vs_h0']
    with (out / 'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (out / 'metrics.json').write_text(json.dumps({'inputs': paths, 'split': args.split, 'metrics': rows}, indent=2), encoding='utf-8')
    print('NOTE: H0 is initial observed latent, NOT ground-truth features at future horizons.')
    print('      Ratios < 1 indicate shrinking across-segment diversity, not proof of collapse.')
    print(f"{'Model':<15} {'H':>3} {'N':>4} {'Std':>9} {'Std/H0':>8} {'EffRank':>9} {'Rank/H0':>8} {'PairL2':>9} {'Pair/H0':>8}")
    for row in rows:
        if row['horizon'] in (0, 1, 5, 10, 20, 30, 40, 50):
            print(f"{row['model']:<15} {row['horizon']:>3} {row['samples']:>4} "
                  f"{row['feature_std_mean']:>9.4f} {row['feature_std_mean_vs_h0']:>8.3f} "
                  f"{row['effective_rank']:>9.2f} {row['effective_rank_vs_h0']:>8.3f} "
                  f"{row['pairwise_l2']:>9.4f} {row['pairwise_l2_vs_h0']:>8.3f}")
    print(f'\nSaved: {out / "metrics.csv"}, {out / "metrics.json"}')


if __name__ == '__main__':
    main()
