"""Exploratory first-sighting Ego rollout + train/val/test Ridge probe.

Requires the already validated evaluate_observed_prefix.py in project root.
Never uses test labels to fit the probe or select its Ridge alpha.
First-sighting labels are red-pixel heuristic candidates; visual review is pending.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from evaluate_observed_prefix import rollout_with_prefix
from memorymaze_lewm.data import cached_episode
from memorymaze_lewm.io import read_json
from memorymaze_lewm.segments import red_pixels
from rlewm_belief_10step.adapter import build_adapter

CHECKPOINT = Path('runs/rlewm_belief_motion_10step/checkpoints/best.pt')
CANDIDATES = Path('data/first_sighting_candidates_v1.json')
OUT = Path('runs/ego_first_sighting_probe_v1')
HORIZONS = (0, 10, 20, 30, 50)
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def ridge_fit(x, y, alpha):
    """Train-only standardized Ridge, dual form with intercept."""
    mean = x.mean(0)
    std = x.std(0)
    std[std < 1e-6] = 1.0
    xs = (x - mean) / std
    ym = y.mean(0)
    gram = xs @ xs.T
    weights = np.linalg.solve(gram + alpha * np.eye(len(xs)), y - ym)
    return {'mean': mean, 'std': std, 'x_train_std': xs, 'dual': weights, 'y_mean': ym}


def ridge_predict(model, x):
    xs = (x - model['mean']) / model['std']
    return (xs @ model['x_train_std'].T) @ model['dual'] + model['y_mean']


def mean_l2(pred, target):
    return float(np.linalg.norm(pred - target, axis=-1).mean())


def source_info(rec):
    return {k: rec[k] for k in ('segment_id', 'episode_id', 'first_seen_step', 'first_seen_frame', 'first_detected_step', 'clear_threshold')}


@torch.inference_mode()
def extract(adapter, records, split, strict):
    latents, targets, meta = [], [], []
    errors = []
    for index, rec in enumerate(records, 1):
        try:
            episode = cached_episode(rec['path'])
            origin = int(rec['origin'])
            sight = int(rec['first_seen_frame'])
            delay = int(rec['first_seen_step'])
            oid = int(rec['object_id'])
            start = origin - 2
            assert delay == sight - origin
            assert delay in (5, 10, 20)
            assert start >= 0
            assert sight + 50 < len(episode['image'])
            assert sight + 50 < len(episode['action'])
            counts = red_pixels(episode['image'][start:sight + 1])
            detected = int(rec['first_detected_frame'])
            assert start <= detected <= sight
            assert np.all(counts[:detected-start] <= int(rec['max_pre_red_pixels']))
            assert counts[detected-start] >= 12
            clear_threshold = int(rec['clear_threshold'])
            consecutive = int(rec['consecutive_clear_frames'])
            assert np.all(counts[-consecutive:] >= clear_threshold)
            assert int(rec['clear_seen_frame']) == sight
            assert not episode['reset'][start:sight + 51].any()
            assert not episode['terminal'][start:sight + 50].any()
            # Episode action index j+1 leaves frame j; identical to validated rollout.
            images = np.asarray(episode['image'][start:sight + 1])
            actions = np.asarray(episode['action'][start + 1:sight + 51])
            assert len(actions) == len(images) - 1 + 50
            full_latents = rollout_with_prefix(adapter, images, actions)
            assert full_latents.shape[0] == 51
            label = np.asarray(episode['targets_vec'][[sight + h for h in HORIZONS], oid], dtype=np.float64)
            assert np.isfinite(label).all()
            sampled = full_latents[list(HORIZONS)].astype(np.float64)
            assert np.isfinite(sampled).all()
            for i, h in enumerate(HORIZONS):
                latents.append(sampled[i]); targets.append(label[i]); meta.append({**source_info(rec), 'horizon': h, 'source_step': sight + h, 'split': split})
        except (AssertionError, ValueError, IndexError, KeyError, RuntimeError) as exc:
            errors.append({'segment_id': rec.get('segment_id'), 'error': repr(exc)})
            if strict:
                raise RuntimeError(f'Invalid segment {rec.get("segment_id")}') from exc
        if index % 10 == 0:
            print(f'{split}: processed {index}/{len(records)}', flush=True)
    if not latents:
        raise RuntimeError(f'No records extracted for {split}: {errors[:3]}')
    return np.stack(latents), np.stack(targets), meta, errors


def report(pred, y, meta):
    err = np.linalg.norm(pred - y, axis=1)
    result = {'overall_mean_l2': float(err.mean()), 'n_rows': len(err), 'n_episodes': len({m['episode_id'] for m in meta})}
    result['by_horizon'] = {str(h): {'mean_l2': float(err[[m['horizon'] == h for m in meta]].mean()), 'n': sum(m['horizon'] == h for m in meta)} for h in HORIZONS}
    result['by_first_seen'] = {}
    for delay in (5, 10, 20):
        ix = [i for i, m in enumerate(meta) if m['first_seen_step'] == delay]
        if ix:
            result['by_first_seen'][str(delay)] = {'mean_l2': float(err[ix].mean()), 'n': len(ix)}
    return result


def bootstrap_by_episode(pred, y, meta, seed=42, n=1000):
    """Resamples episodes, not individual horizon rows."""
    names = sorted({m['episode_id'] for m in meta})
    rng = np.random.default_rng(seed)
    episodes = [np.array([i for i, m in enumerate(meta) if m['episode_id'] == name], dtype=int) for name in names]
    if len(names) < 2:
        return None
    values = []
    for _ in range(n):
        indices = np.concatenate([episodes[j] for j in rng.integers(0, len(names), size=len(names))])
        values.append(mean_l2(pred[indices], y[indices]))
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--segments', default=str(CANDIDATES))
    parser.add_argument('--out', default=str(OUT))
    parser.add_argument('--allow-skips', action='store_true')
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(3)
    segments = read_json(args.segments)['segments']
    selected = {s: [r for r in segments if r['split'] == s] for s in ('probe_train', 'probe_val', 'test')}
    paths = {s: {r['path'] for r in recs} for s, recs in selected.items()}
    for a in paths:
        for b in paths:
            if a != b and paths[a] & paths[b]:
                raise RuntimeError(f'Episode leakage between {a} and {b}')
    print('Segments:', {s: len(r) for s, r in selected.items()}, flush=True)
    print('Clear-seen distribution:', {s: dict(Counter(r['first_seen_step'] for r in selected[s])) for s in selected}, flush=True)
    print('NOTE: candidates are heuristic and not visually reviewed.', flush=True)
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    adapter = build_adapter(ckpt, args.device)
    groups = {}
    skips = {}
    for split, recs in selected.items():
        x, y, meta, errs = extract(adapter, recs, split, strict=not args.allow_skips)
        groups[split] = (x, y, meta)
        skips[split] = errs
        print(f'{split}: {len(meta)} rows; {len(meta)//len(HORIZONS)} segments; skipped {len(errs)}', flush=True)
    xtr, ytr, mtr = groups['probe_train']
    xv, yv, mv = groups['probe_val']
    xt, yt, mt = groups['test']
    if len({m['episode_id'] for m in mtr}) < 10 or len({m['episode_id'] for m in mv}) < 3:
        raise RuntimeError('Too few episodes to fit/select probe')
    best_alpha, best_val, best_model = None, float('inf'), None
    scores = {}
    for alpha in ALPHAS:
        model = ridge_fit(xtr, ytr, alpha)
        score = mean_l2(ridge_predict(model, xv), yv)
        scores[str(alpha)] = score
        if score < best_val:
            best_alpha, best_val, best_model = alpha, score, model
    pred_test = ridge_predict(best_model, xt)
    train_mean = ytr.mean(0)
    # Weak non-visual baseline: train-set mean target, no action or true odometry.
    constant_test = np.broadcast_to(train_mean, yt.shape)
    metrics = {
        'purpose': 'clear_sighting_variable_delay_variable_horizon_exploratory',
        'warning': 'clear sighting based on red-pixel heuristic; no visual review; observed-prefix inference may be out-of-training-distribution; episodes within split may contribute multiple correlated segments',
        'checkpoint': str(CHECKPOINT),
        'segments': args.segments,
        'horizons': list(HORIZONS),
        'alpha_grid': list(ALPHAS),
        'validation_scores_by_alpha': scores,
        'best_alpha': best_alpha,
        'train': {'n_episodes': len({m['episode_id'] for m in mtr}), 'n_rows': len(mtr)},
        'validation': {'n_episodes': len({m['episode_id'] for m in mv}), 'n_rows': len(mv), 'selected_mean_l2': best_val},
        'test': report(pred_test, yt, mt),
        'test_episode_bootstrap_95ci': bootstrap_by_episode(pred_test, yt, mt),
        'test_constant_target_mean': report(constant_test, yt, mt),
        'skipped': skips,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + '\n')
    np.savez_compressed(out / 'probe.npz',
        mean=best_model['mean'], std=best_model['std'],
        x_train_std=best_model['x_train_std'], dual=best_model['dual'], y_mean=best_model['y_mean'],
        alpha=np.array(best_alpha))
    np.savez_compressed(out / 'test_predictions.npz',
        latent=xt, target=yt, prediction=pred_test, baseline_prediction=constant_test,
        error=np.linalg.norm(pred_test-yt, axis=-1),
        horizon=np.asarray([m['horizon'] for m in mt]),
        first_seen_step=np.asarray([m['first_seen_step'] for m in mt]),
        episode=np.asarray([m['episode_id'] for m in mt]),
        segment=np.asarray([m['segment_id'] for m in mt]))
    print('Selected alpha (validation):', best_alpha, flush=True)
    print('Test mean L2:', metrics['test']['overall_mean_l2'], flush=True)
    print('Test constant-mean baseline L2:', metrics['test_constant_target_mean']['overall_mean_l2'], flush=True)
    print('Test episodic bootstrap 95% CI:', metrics['test_episode_bootstrap_95ci'], flush=True)
    for h, item in metrics['test']['by_horizon'].items():
        print(f'H{h}: L2={item["mean_l2"]:.4f} n={item["n"]}', flush=True)
    print('Saved:', out, flush=True)


if __name__ == '__main__':
    main()
