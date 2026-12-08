"""Evaluate an Ego GRU with a longer real-image observation prefix.

For each existing test segment with origin t, read 3+K true frames ending at t,
then blind-rollout 50 steps. This is a *prefix-length diagnostic*, not yet a
verified first-ball-visibility test. Does not modify or retrain any checkpoint.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from memorymaze_lewm.data import cached_episode, normalize_action, preprocess
from memorymaze_lewm.evaluate import episode_metrics
from memorymaze_lewm.io import read_json
from memorymaze_lewm.probe import predict
from rlewm_belief_10step.adapter import build_adapter

CHECKPOINT = Path('runs/rlewm_belief_motion_10step/checkpoints/best.pt')
SEGMENTS = Path('data/rlewm_probe_segments.json')
REFERENCE = Path('runs/rlewm_belief_motion_10step_rollout/test.npz')
PROBE = Path('runs/rlewm_belief_motion_10step_probe/probe.npz')
OUT_ROOT = Path('runs/ego_observed_prefix_v1')
HORIZON = 50


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key].copy() for key in f.files}


@torch.inference_mode()
def rollout_with_prefix(adapter, image_frames, action_frames):
    """Frame 0 is first observed; action[i] leaves frame i.

    This project's episode action index for frame j is j+1, as in the
    existing BeliefAdapter.rollout and memorymaze_lewm rollout segments.
    """
    model, device = adapter.model, adapter.device
    pixels = preprocess(image_frames, adapter.config['image_size']).unsqueeze(0).to(device)
    observed = model.encode({'pixels': pixels})['emb']
    actions = torch.from_numpy(normalize_action(action_frames, adapter.stats)).unsqueeze(0).to(device)
    action_embeddings = model.action_encoder(actions)
    obs_count = observed.shape[1]
    if obs_count < 3 or action_embeddings.shape[1] != obs_count - 1 + HORIZON:
        raise ValueError('Observation/action lengths do not align')

    hidden = model.initial_memory(1, observed.device, observed.dtype)
    for i in range(2):
        hidden = model.memory_step(observed[:, i], action_embeddings[:, i], hidden)

    # Continue hidden state through actual observed frames, without resetting it.
    # The next actual observed latent replaces any one-step prediction.
    for i in range(2, obs_count - 1):
        _, hidden = model.predict_with_belief(observed[:, i], action_embeddings[:, i], hidden)

    current = observed[:, -1]
    outputs = [current[0].cpu().numpy()]
    for k in range(HORIZON):
        current, hidden = model.predict_with_belief(
            current, action_embeddings[:, obs_count - 1 + k], hidden
        )
        outputs.append(current[0].cpu().numpy())
    return np.asarray(outputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--extra', type=int, default=0,
                        help='Additional observed frames before original t-2..t; e.g. 0,5,10,20')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.extra < 0:
        raise ValueError('--extra must be nonnegative')
    torch.set_num_threads(3)
    out = OUT_ROOT / f'extra_{args.extra:02d}'
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output already exists: {out}')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')

    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    adapter = build_adapter(ckpt, args.device)
    probe = load_npz(PROBE)
    ref = load_npz(REFERENCE)
    segment_map = {str(s['segment_id']): s for s in read_json(SEGMENTS)['segments']}

    records = []
    skipped = []
    max_ref_diff = 0.0
    all_segments = np.unique(ref['segment'])
    for number, sid in enumerate(all_segments, 1):
        segment = segment_map[str(sid)]
        episode = cached_episode(segment['path'])
        t = int(segment['origin'])
        start = t - args.extra - 2
        end = t + 1
        rows = np.flatnonzero(ref['segment'] == sid)
        order = np.argsort(ref['horizon'][rows])
        rows = rows[order]
        expected_h = np.arange(HORIZON + 1)
        if not np.array_equal(ref['horizon'][rows].astype(int), expected_h):
            raise ValueError(f'Missing horizons for segment {sid}')
        if not np.array_equal(ref['source_step'][rows].astype(int), t + expected_h):
            raise ValueError(f'Incorrect origin for segment {sid}')
        # This diagnostic needs an observed prefix and future actions, all in bounds.
        if start < 0 or t + HORIZON + 1 > len(episode['action']):
            skipped.append({'segment': str(sid), 'origin': t, 'reason': 'out_of_bounds'})
            continue
        images = np.asarray(episode['image'][start:end])
        actions = np.asarray(episode['action'][start + 1:t + HORIZON + 1])
        if len(images) != 3 + args.extra or len(actions) != 2 + args.extra + HORIZON:
            skipped.append({'segment': str(sid), 'origin': t, 'reason': 'wrong_lengths'})
            continue
        latents = rollout_with_prefix(adapter, images, actions)
        if args.extra == 0:
            delta = float(np.max(np.abs(latents - ref['latent'][rows])))
            max_ref_diff = max(max_ref_diff, delta)
            if delta > 1e-4:
                raise RuntimeError(f'Original rollout mismatch sid={sid}: {delta:.6g}')
        predictions = predict(probe, latents)
        targets = np.asarray(ref['target'][rows], dtype=np.float64)
        error = np.linalg.norm(predictions - targets, axis=1)
        records.append((sid, ref['episode'][rows], latents, predictions, targets, error))
        if number % 30 == 0:
            print(f'Processed {number}/{len(all_segments)} segments', flush=True)
    if not records:
        raise RuntimeError('No eligible segments')

    episode_ids = np.concatenate([r[1] for r in records])
    horizon_ids = np.tile(np.arange(HORIZON + 1), len(records))
    errors = np.concatenate([r[5] for r in records])
    metrics = episode_metrics(errors, episode_ids, horizon_ids, steps=list(range(HORIZON + 1)))
    print(f'Extra observed frames: {args.extra}')
    print(f'Eligible segments: {len(records)}/{len(all_segments)}; skipped: {len(skipped)}')
    if args.extra == 0:
        print(f'Max original rollout latent difference: {max_ref_diff:.9g}')
    print('Horizon    Probe L2')
    for h in [0, 1, 5, 10, 20, 30, 40, 50]:
        print(f'H{h:<8} {metrics[str(h)]["mean_l2"]:.4f}')

    out.mkdir(parents=True, exist_ok=True)
    (out / 'metrics.json').write_text(json.dumps({
        'experiment': 'observed_prefix_diagnostic_not_first_visibility',
        'extra_observed_frames': args.extra,
        'num_eligible_segments': len(records),
        'num_skipped_segments': len(skipped),
        'max_reference_latent_difference': max_ref_diff if args.extra == 0 else None,
        'model': metrics,
        'skipped': skipped,
    }, indent=2) + '\n')
    np.savez_compressed(out / 'predictions.npz',
        segment=np.concatenate([np.repeat(str(r[0]), HORIZON + 1) for r in records]),
        episode=episode_ids,
        horizon=horizon_ids,
        latent=np.concatenate([r[2] for r in records]),
        prediction=np.concatenate([r[3] for r in records]),
        target=np.concatenate([r[4] for r in records]),
        error=errors,
    )
    print('Saved:', out, flush=True)


if __name__ == '__main__':
    main()
