"""Extract 1024-D Belief hidden states for the shared Memory Maze probe protocol.

Does not train or modify model weights. Never passes future images or targets to adapter.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from memorymaze_lewm.data import cached_episode
from memorymaze_lewm.io import read_json, sha256, write_json
from rlewm_belief.adapter import build_adapter

SPLITS = ('probe_train', 'probe_val', 'test')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--segments', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    p.add_argument('--max-segments', type=int, default=None)
    p.add_argument('--threads', type=int, default=3)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {out}')
    out.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    adapter = build_adapter(checkpoint, a.device)
    hidden_dim = adapter.model.hidden_dim
    records = [s for s in read_json(a.segments)['segments'] if s['review_status'] == 'approved']
    if a.max_segments is not None:
        records = records[:a.max_segments]
    groups = {split: [] for split in SPLITS}
    failures = []

    for seg in records:
        captured = []
        def capture(_module, _inputs, output):
            if output.shape != (1, hidden_dim):
                raise ValueError(f'Unexpected GRU output shape {tuple(output.shape)}')
            captured.append(output.detach().cpu().numpy()[0].copy())
        hook = adapter.model.memory.register_forward_hook(capture)
        try:
            d = cached_episode(seg['path'])
            t, oid = seg['origin'], seg['object_id']
            if t < 2 or t + 50 >= len(d['image']):
                raise ValueError('Segment too short for 50-step protocol')
            if len(seg['visibility']) < 51:
                raise ValueError('Visibility metadata missing horizons')
            images = d['image'][t-2:t+1]
            past_actions = d['action'][t-1:t+1].astype(np.float32)
            future_actions = d['action'][t+1:t+51].astype(np.float32)
            initial = adapter.initial_latent(images)
            future = adapter.rollout(images, past_actions, future_actions)
            if initial.shape != (192,) or future.shape != (50, 192):
                raise ValueError(f'Unexpected latent shape {initial.shape}, {future.shape}')
            if len(captured) != 52:
                raise ValueError(f'Expected 52 GRU calls, got {len(captured)}')
            # Calls 0,1: observed transitions; calls 2..51: future action transitions.
            # h=0 is state after both observed transitions; h=1..50 are subsequent states.
            hidden = np.stack(captured[1:], axis=0)
            if hidden.shape != (51, hidden_dim) or not np.isfinite(hidden).all():
                raise ValueError('Invalid belief states')
            for h in range(51):
                groups[seg['split']].append({
                    'latent': hidden[h], 'target': d['targets_vec'][t+h, oid],
                    'episode': seg['episode_id'], 'segment': seg['segment_id'],
                    'horizon': h, 'source_step': t+h, 'object_id': oid,
                    'latent_source': 'observed' if h == 0 else 'predicted',
                    'visibility': seg['visibility'][h], 'review_status': seg['review_status'],
                })
            print(f'{seg["split"]}: {seg["segment_id"]} OK', flush=True)
        except Exception as exc:
            failures.append({'segment_id': seg['segment_id'], 'split': seg['split'], 'error': repr(exc)})
            print(f'FAILED {seg["segment_id"]}: {exc!r}', flush=True)
        finally:
            hook.remove()

    for split, rows in groups.items():
        if rows:
            np.savez_compressed(out / f'{split}.npz', **{
                k: np.stack([r[k] for r in rows]) for k in rows[0]
            })
    write_json(out / 'failures.json', failures)
    write_json(out / 'provenance.json', {
        'checkpoint': str(Path(a.checkpoint).resolve()),
        'checkpoint_hash': sha256(a.checkpoint),
        'segments_path': str(Path(a.segments).resolve()),
        'segments_hash': sha256(a.segments),
        'feature': 'belief_GRU_hidden',
        'feature_dim': hidden_dim,
        'horizon_zero_kind': 'hidden after two observed transitions',
        'input_policy': 'three initial RGB frames; future actions only; no future RGB/targets to adapter',
        'horizons': list(range(51)),
        'attempted_segments': len(records),
        'successful_segments': len(records)-len(failures),
        'failures': failures,
        'claim': 'reviewed initial contexts; per-step visibility may remain heuristic',
    })
    if failures:
        raise RuntimeError(f'{len(failures)} failed segments; see {out}/failures.json')
    print('SUCCESS', len(records), 'segments; hidden_dim', hidden_dim, flush=True)

if __name__ == '__main__':
    main()
