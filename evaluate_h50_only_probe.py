"""H50-only Ridge probe vs mixed-horizon probe on existing Clear-Sighting t30.

Requires project files:
  evaluate_clear_sighting_probe.py, evaluate_observed_prefix.py,
  data/clear_sighting_v1/threshold_30.json,
  runs/ego_clear_sighting_t30_v1/test_predictions.npz,
  runs/ego_clear_sighting_seen_masked_t30_fixed_v1/paired_predictions.npz.

Re-extracts TRAIN and VAL latents using the frozen Ego model (not test),
fits only H50 rows, chooses Ridge alpha with only H50 VAL rows,
then reuses precomputed paired Seen/Masked TEST latents for all horizons.
No test labels are used for probe fitting or hyperparameter selection.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_clear_sighting_probe import (
    ALPHAS, HORIZONS, extract, mean_l2, ridge_fit, ridge_predict,
)
from memorymaze_lewm.io import read_json, sha256
from rlewm_belief_10step.adapter import build_adapter

DEFAULT_SEGMENTS = 'data/clear_sighting_v1/threshold_30.json'
DEFAULT_CHECKPOINT = 'runs/rlewm_belief_motion_10step/checkpoints/best.pt'
DEFAULT_MIXED = 'runs/ego_clear_sighting_t30_v1'
DEFAULT_PAIRED = 'runs/ego_clear_sighting_seen_masked_t30_fixed_v1'
DEFAULT_OUT = 'runs/ego_clear_sighting_h50_only_v1'


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def summarize(prediction, target, horizons):
    err = np.linalg.norm(prediction - target, axis=-1)
    return {'overall_l2': float(err.mean()),
            'by_horizon': {str(h): {'n': int(np.sum(horizons == h)),
                                   'l2': float(err[horizons == h].mean())}
                           for h in HORIZONS}}


def episode_paired_ci(delta, episodes, horizons, seed=42, repetitions=2000):
    unique, inverse = np.unique(episodes, return_inverse=True)
    clusters = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    if len(clusters) < 2:
        raise RuntimeError('Not enough independent episodes for paired bootstrap')
    rng = np.random.default_rng(seed)
    ci = {}
    for h in HORIZONS:
        by_cluster = [c[horizons[c] == h] for c in clusters]
        if any(not len(c) for c in by_cluster):
            raise RuntimeError(f'Missing horizon H{h} in at least one episode')
        samples = np.empty(repetitions, dtype=np.float64)
        for b in range(repetitions):
            idx = np.concatenate([by_cluster[i] for i in rng.integers(0, len(clusters), size=len(clusters))])
            samples[b] = delta[idx].mean()
        ci[str(h)] = [float(v) for v in np.percentile(samples, [2.5, 97.5])]
    return ci


def key_index(d):
    keys = list(zip(d['segment'].astype(str), d['horizon'].astype(int)))
    if len(keys) != len(set(keys)):
        raise RuntimeError('Duplicate segment/horizon rows')
    return {key: i for i, key in enumerate(keys)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--segments', default=DEFAULT_SEGMENTS)
    ap.add_argument('--checkpoint', default=DEFAULT_CHECKPOINT)
    ap.add_argument('--mixed', default=DEFAULT_MIXED)
    ap.add_argument('--paired', default=DEFAULT_PAIRED)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output already exists: {out}')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(3)

    mixed_path = Path(args.mixed)
    paired_path = Path(args.paired)
    mixed_metrics = read_json(str(mixed_path / 'metrics.json'))
    paired_metrics = read_json(str(paired_path / 'metrics.json'))
    if Path(mixed_metrics['segments']).resolve() != Path(args.segments).resolve():
        raise RuntimeError('Mixed-horizon dataset differs')
    if Path(paired_metrics['segments']).resolve() != Path(args.segments).resolve():
        raise RuntimeError('Paired dataset differs')
    if Path(mixed_metrics['checkpoint']) != Path(args.checkpoint):
        raise RuntimeError('Mixed model checkpoint differs')
    if Path(paired_metrics['checkpoint']) != Path(args.checkpoint):
        raise RuntimeError('Paired model checkpoint differs')
    if paired_metrics['source_hashes']['segments'] != sha256(args.segments):
        raise RuntimeError('Segments contents changed since paired rollout')
    if paired_metrics['source_hashes']['checkpoint'] != sha256(args.checkpoint):
        raise RuntimeError('Checkpoint contents changed since paired rollout')

    records = read_json(args.segments)['segments']
    train = [s for s in records if s['split'] == 'probe_train']
    val = [s for s in records if s['split'] == 'probe_val']
    test_ids = {s['segment_id'] for s in records if s['split'] == 'test'}
    paths = [set(s['episode_id'] for s in seq) for seq in (train, val)]
    paths.append(set(s['episode_id'] for s in records if s['split'] == 'test'))
    if paths[0] & paths[1] or paths[0] & paths[2] or paths[1] & paths[2]:
        raise RuntimeError('Episode leakage between splits')

    # Existing test latents already computed; no test GPU rollout needed.
    paired = load_npz(paired_path / 'paired_predictions.npz')
    mixed = load_npz(mixed_path / 'test_predictions.npz')
    required = ('segment', 'episode', 'horizon', 'target',
                'seen_prediction', 'masked_prediction', 'seen_latent', 'masked_latent')
    if any(k not in paired for k in required):
        raise KeyError(f'Paired file missing fields: {set(required) - set(paired)}')
    mixed_idx = key_index(mixed)
    paired_idx = key_index(paired)
    if set(mixed_idx) != set(paired_idx):
        raise RuntimeError('Mixed and paired test rows differ')
    if {sid for sid, _ in paired_idx} != test_ids:
        raise RuntimeError('Test segment IDs differ from dataset')
    order = np.array([paired_idx[k] for k in mixed_idx], dtype=int)
    for k in ('episode', 'target'):
        a, b = mixed[k], paired[k][order]
        if not np.array_equal(a, b):
            raise RuntimeError(f'Mixed/paired {k} does not match')
    for mk, pk in [('latent', 'seen_latent'), ('prediction', 'seen_prediction')]:
        diff = float(np.max(np.abs(mixed[mk].astype(np.float64) - paired[pk][order].astype(np.float64))))
        if diff > 1e-5:
            raise RuntimeError(f'Seen test {mk} differs: {diff}')
    h = mixed['horizon'].astype(int)
    if set(np.unique(h)) != set(HORIZONS):
        raise RuntimeError('Unexpected horizon set')
    print('Paired Seen/Masked test latents verified, rows:', len(h), flush=True)

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    adapter = build_adapter(ckpt, args.device)
    print('Extracting train and val with frozen Ego model', flush=True)
    xtr, ytr, mtr, skips_tr = extract(adapter, train, 'probe_train', strict=True)
    xv, yv, mv, skips_val = extract(adapter, val, 'probe_val', strict=True)
    if skips_tr or skips_val:
        raise RuntimeError('Unexpected skipped segments')
    mask_tr = np.fromiter((m['horizon'] == 50 for m in mtr), dtype=bool)
    mask_val = np.fromiter((m['horizon'] == 50 for m in mv), dtype=bool)
    xtr, ytr = xtr[mask_tr], ytr[mask_tr]
    xv, yv = xv[mask_val], yv[mask_val]
    if len(xtr) != len(train) or len(xv) != len(val):
        raise RuntimeError('H50 row extraction mismatch')
    print(f'Fitting H50-only Ridge: train={len(xtr)}, val={len(xv)}', flush=True)
    best_alpha, best_val, best_model = None, float('inf'), None
    validation = {}
    for alpha in ALPHAS:
        model = ridge_fit(xtr, ytr, alpha)
        score = mean_l2(ridge_predict(model, xv), yv)
        validation[str(alpha)] = score
        print(f'alpha={alpha}: validation H50 L2={score:.6f}', flush=True)
        if score < best_val:
            best_alpha, best_val, best_model = alpha, score, model
    del adapter
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    target = mixed['target'].astype(np.float64)
    seen_latent = paired['seen_latent'][order].astype(np.float64)
    masked_latent = paired['masked_latent'][order].astype(np.float64)
    pred_seen = ridge_predict(best_model, seen_latent)
    pred_mask = ridge_predict(best_model, masked_latent)
    mixed_pred_seen = mixed['prediction'].astype(np.float64)
    mixed_pred_mask = paired['masked_prediction'][order].astype(np.float64)
    seen_error = np.linalg.norm(pred_seen - target, axis=-1)
    masked_error = np.linalg.norm(pred_mask - target, axis=-1)
    mixed_seen_error = np.linalg.norm(mixed_pred_seen - target, axis=-1)
    mixed_mask_error = np.linalg.norm(mixed_pred_mask - target, axis=-1)
    episodes = mixed['episode'].astype(str)

    delta = masked_error - seen_error
    ci = episode_paired_ci(delta, episodes, h)
    rows = {}
    for step in HORIZONS:
        sel = h == step
        rows[str(step)] = {
            'n': int(sel.sum()),
            'mixed_seen_l2': float(mixed_seen_error[sel].mean()),
            'mixed_masked_l2': float(mixed_mask_error[sel].mean()),
            'h50only_seen_l2': float(seen_error[sel].mean()),
            'h50only_masked_l2': float(masked_error[sel].mean()),
            'h50only_delta_masked_minus_seen': float(delta[sel].mean()),
            'h50only_delta_episode_bootstrap_95ci': ci[str(step)],
        }
    result = {
        'experiment': 'clear_sighting_h50_only_probe_paired_test',
        'warning': 'Candidacy and ball masks are red-pixel heuristics; image review pending. H50-only probe applied to H0..H30 is out-of-training-horizon distribution.',
        'source': {'segments': args.segments, 'checkpoint': args.checkpoint,
                   'mixed': args.mixed, 'paired': args.paired,
                   'segments_sha256': sha256(args.segments),
                   'checkpoint_sha256': sha256(args.checkpoint)},
        'train': {'horizon': 50, 'n_rows': len(xtr), 'n_episodes': len(paths[0])},
        'validation': {'horizon': 50, 'n_rows': len(xv), 'n_episodes': len(paths[1]),
                       'scores_by_alpha': validation, 'best_alpha': best_alpha, 'best_l2': best_val},
        'test': {'n_segments': len(test_ids), 'n_episodes': len(paths[2]),
                 'by_horizon': rows, 'overall_h50only_seen_l2': float(seen_error.mean()),
                 'overall_h50only_masked_l2': float(masked_error.mean())},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    np.savez_compressed(out / 'probe.npz',
                        mean=best_model['mean'], std=best_model['std'],
                        x_train_std=best_model['x_train_std'], dual=best_model['dual'],
                        y_mean=best_model['y_mean'], alpha=np.array(best_alpha))
    np.savez_compressed(out / 'test_predictions.npz',
                        segment=mixed['segment'], episode=mixed['episode'], horizon=h,
                        target=target, seen_prediction=pred_seen, masked_prediction=pred_mask,
                        seen_error=seen_error, masked_error=masked_error, delta=delta,
                        mixed_seen_prediction=mixed_pred_seen, mixed_masked_prediction=mixed_pred_mask)
    print('\nH50-ONLY vs MIXED (same test latents, paired seen/masked)', flush=True)
    print('Selected alpha:', best_alpha, 'Validation H50 L2:', round(best_val, 5), flush=True)
    print('Horizon  Mixed Seen  H50-only Seen  H50-only Masked  Masked-Seen  95% episode CI', flush=True)
    for step in HORIZONS:
        r = rows[str(step)]
        print(f'H{step:<7} {r["mixed_seen_l2"]:>10.4f}  {r["h50only_seen_l2"]:>13.4f}  '
              f'{r["h50only_masked_l2"]:>15.4f}  {r["h50only_delta_masked_minus_seen"]:>+11.4f}  '
              f'{r["h50only_delta_episode_bootstrap_95ci"]}', flush=True)
    print('Saved:', out, flush=True)


if __name__ == '__main__':
    main()
