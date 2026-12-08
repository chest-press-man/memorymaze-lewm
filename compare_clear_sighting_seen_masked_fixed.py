"""Paired Seen vs red-object-masked test for Ego Clear-Sighting t30.

Seen probe/predictions are frozen and reused from the previously completed
clear-sighting run. Only the observed RGB prefix is changed for Masked.

The red-pixel mask is a *heuristic*, not ground-truth instance segmentation.
Inspect the saved image review sheets before using results for research claims.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, distance_transform_edt

from evaluate_observed_prefix import rollout_with_prefix
from memorymaze_lewm.data import cached_episode
from memorymaze_lewm.io import read_json, sha256
from memorymaze_lewm.segments import red_pixels
from rlewm_belief_10step.adapter import build_adapter

HORIZONS = (0, 10, 20, 30, 50)
DEFAULT_SEGMENTS = 'data/clear_sighting_v1/threshold_30.json'
DEFAULT_SEEN = 'runs/ego_clear_sighting_t30_v1'
DEFAULT_OUT = 'runs/ego_clear_sighting_seen_masked_t30_v1'
CHECKPOINT = 'runs/rlewm_belief_motion_10step/checkpoints/best.pt'


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def ridge_predict(probe, x):
    xs = (x - probe['mean']) / probe['std']
    return (xs @ probe['x_train_std'].T) @ probe['dual'] + probe['y_mean']


def red_mask(image):
    a = image.astype(np.float32)
    mask = (a[..., 0] > 60) & (a[..., 0] > 1.8 * a[..., 1]) & (a[..., 0] > 1.8 * a[..., 2])
    # Same central-image region as memorymaze_lewm.segments.red_pixels.
    mask[:2] = False
    mask[-2:] = False
    mask[:, :2] = False
    mask[:, -2:] = False
    return mask


def mask_frame(frame, dilation=2):
    """Nearest-surrounding-pixel fill. Approximate background, not true inpainting."""
    red = red_mask(frame)
    count = int(red.sum())
    if count == 0:
        return frame.copy(), np.zeros(red.shape, dtype=bool), 0
    area = binary_dilation(red, iterations=dilation) if dilation else red
    # Never touch HUD/border: important when thresholding red UI pixels.
    area[:2] = False
    area[-2:] = False
    area[:, :2] = False
    area[:, -2:] = False
    if area.all():
        raise RuntimeError('Mask occupies entire frame')
    # Do not sample a donor pixel from any red region, including the
    # 2-pixel image border excluded from the target mask. Otherwise a
    # border red pixel can be copied into the interior and re-detected.
    a = frame.astype(np.float32)
    red_anywhere = (a[..., 0] > 60) & (a[..., 0] > 1.8 * a[..., 1]) & (a[..., 0] > 1.8 * a[..., 2])
    unsafe_donor = area | red_anywhere
    if unsafe_donor.all():
        raise RuntimeError('No safe non-red donor pixels')
    ix = distance_transform_edt(unsafe_donor, return_distances=False, return_indices=True)
    filled = frame.copy()
    donor = frame[tuple(ix)]
    filled[area] = donor[area]
    if red_mask(filled).any():
        # Detect leakage rather than silently changing the masking policy.
        raise RuntimeError('Red pixels remain after masking')
    return filled, area, count


def mask_prefix(images, dilation):
    changed = images.copy()
    masks = []
    counts = []
    for i in range(len(images)):
        changed[i], area, count = mask_frame(images[i], dilation)
        masks.append(area)
        counts.append(count)
    return changed, np.stack(masks), np.asarray(counts)


def save_review(path, original, masked, areas, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    count = len(original)
    # Show start, pre-detection, detection, pre-clear, clear.
    origin = int(rec['origin'])
    start = origin - 2
    det_i = int(rec['first_detected_frame']) - start
    indices = sorted({0, max(0, det_i - 1), det_i, max(0, count - 2), count - 1})
    width = 3 * 192
    sheet = Image.new('RGB', (width, len(indices) * 146 + 28), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((5, 5), f"{rec['segment_id']}  seen/masked/marked", fill='black')
    for r, i in enumerate(indices):
        y = 28 + r * 146
        annotated = original[i].copy()
        annotated[areas[i]] = np.array([255, 0, 255], dtype=np.uint8)
        for col, arr in enumerate((original[i], masked[i], annotated)):
            sheet.paste(Image.fromarray(arr).resize((192, 128), Image.Resampling.NEAREST), (col * 192, y))
        draw.text((2, y + 128), f'frame={start+i} original | masked | changed magenta', fill='black')
    sheet.save(path)


def report_for_horizon(err, horizon):
    return {str(h): {'n': int(np.sum(horizon == h)), 'mean_l2': float(err[horizon == h].mean())} for h in HORIZONS}


def paired_episode_ci(delta, episodes, horizons, seed=42, repetitions=2000):
    unique, group_idx = np.unique(episodes, return_inverse=True)
    groups = [np.flatnonzero(group_idx == i) for i in range(len(unique))]
    rng = np.random.default_rng(seed)
    stats = {'overall': [], **{str(h): [] for h in HORIZONS}}
    for _ in range(repetitions):
        sel = np.concatenate([groups[i] for i in rng.integers(0, len(groups), size=len(groups))])
        stats['overall'].append(float(delta[sel].mean()))
        for h in HORIZONS:
            sub = sel[horizons[sel] == h]
            stats[str(h)].append(float(delta[sub].mean()))
    return {key: [float(x) for x in np.percentile(values, [2.5, 97.5])] for key, values in stats.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--segments', default=DEFAULT_SEGMENTS)
    ap.add_argument('--seen', default=DEFAULT_SEEN)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--checkpoint', default=CHECKPOINT)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--dilation', type=int, default=2)
    ap.add_argument('--review-count', type=int, default=18)
    ap.add_argument('--verify-seen-count', type=int, default=3)
    args = ap.parse_args()
    if args.dilation < 0 or args.review_count < 0 or args.verify_seen_count < 1:
        raise ValueError('Invalid dilation/review/verify count')
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output already exists: {out}')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(3)

    records = [r for r in read_json(args.segments)['segments'] if r['split'] == 'test']
    by_id = {str(r['segment_id']): r for r in records}
    if len(by_id) != len(records):
        raise RuntimeError('Duplicate segment IDs')
    saved = load_npz(Path(args.seen) / 'test_predictions.npz')
    probe = load_npz(Path(args.seen) / 'probe.npz')
    seen_metrics = read_json(str(Path(args.seen) / 'metrics.json'))
    if Path(seen_metrics['segments']).resolve() != Path(args.segments).resolve():
        raise RuntimeError('Seen run was generated from a different segment file')
    if 'checkpoint' in seen_metrics and Path(seen_metrics['checkpoint']) != Path(args.checkpoint):
        raise RuntimeError('Checkpoint path differs from original Seen experiment')
    keys = ('segment', 'episode', 'horizon', 'target', 'prediction', 'latent', 'error')
    for k in keys:
        if k not in saved:
            raise KeyError(f'Missing seen prediction array: {k}')
    if not np.array_equal(np.unique(saved['horizon']), np.array(HORIZONS)):
        raise RuntimeError('Seen horizon list differs')
    seen_again = ridge_predict(probe, saved['latent'].astype(np.float64))
    verify_pred = float(np.max(np.abs(seen_again - saved['prediction'])))
    if verify_pred > 1e-5:
        raise RuntimeError(f'Saved probe predictions cannot be reproduced: {verify_pred}')
    print('Seen saved predictions reproduced; max abs diff:', verify_pred, flush=True)
    ref_rows = defaultdict(list)
    for i, sid in enumerate(saved['segment'].astype(str)):
        ref_rows[sid].append(i)
    if set(ref_rows) != set(by_id):
        raise RuntimeError('Seen test segment set differs from current t30 candidates')
    for sid, idx in ref_rows.items():
        h = saved['horizon'][idx].astype(int)
        if len(idx) != len(HORIZONS) or sorted(h) != list(HORIZONS):
            raise RuntimeError(f'Wrong horizon rows for {sid}')

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    adapter = build_adapter(ckpt, args.device)
    masked_latents = np.zeros_like(saved['latent'])
    edited_pixels = []
    seen_diff_max = 0.0
    for n, rec in enumerate(records, 1):
        sid = str(rec['segment_id'])
        rows = np.asarray(ref_rows[sid], dtype=int)
        origin = int(rec['origin'])
        clear = int(rec['clear_seen_frame'])
        start = origin - 2
        episode = cached_episode(rec['path'])
        if start < 0 or clear + 50 >= len(episode['image']) or clear + 50 >= len(episode['action']):
            raise RuntimeError(f'Out of bounds {sid}')
        images = np.asarray(episode['image'][start:clear + 1])
        actions = np.asarray(episode['action'][start + 1:clear + 51])
        if len(actions) != len(images) - 1 + 50:
            raise RuntimeError(f'Action/frame mismatch {sid}')
        det = int(rec['first_detected_frame']) - start
        counts = red_pixels(images)
        threshold = int(rec['clear_threshold'])
        if not (0 <= det < len(images) and counts[det] >= 12 and counts[-1] >= threshold):
            raise RuntimeError(f'Sighting failed validation for {sid}')
        for row in rows:
            h = int(saved['horizon'][row])
            if not np.allclose(saved['target'][row], episode['targets_vec'][clear + h, int(rec['object_id'])], atol=1e-5):
                raise RuntimeError(f'Target or horizon mismatch for {sid} H{h}')
            if str(saved['episode'][row]) != str(rec['episode_id']):
                raise RuntimeError(f'Episode mismatch {sid}')
        # A small deterministic set replays Seen to verify identical rollout semantics.
        if n <= args.verify_seen_count:
            seen_replayed = rollout_with_prefix(adapter, images, actions)
            for row in rows:
                diff = float(np.max(np.abs(seen_replayed[int(saved['horizon'][row])] - saved['latent'][row])))
                seen_diff_max = max(seen_diff_max, diff)
            if seen_diff_max > 1e-4:
                raise RuntimeError(f'Seen rollout differs from saved latent: {seen_diff_max}')
        changed, areas, red_counts = mask_prefix(images, args.dilation)
        if not areas.any() or not areas[det:].any():
            raise RuntimeError(f'No red object masked in {sid}')
        if n <= args.review_count:
            save_review(out / 'review' / f'{n:03d}.png', images, changed, areas, rec)
        rollout = rollout_with_prefix(adapter, changed, actions)
        for row in rows:
            masked_latents[row] = rollout[int(saved['horizon'][row])]
        edited_pixels.append({'segment_id': sid, 'n_frames': len(images),
                              'frames_modified': int(areas.reshape(len(images), -1).any(1).sum()),
                              'pixels_modified': int(areas.sum()),
                              'red_pixels_before': int(red_counts.sum()),
                              'red_pixels_after': int(red_pixels(changed).sum())})
        if n % 25 == 0 or n == len(records):
            print(f'Masked rollout processed {n}/{len(records)}', flush=True)

    pred_masked = ridge_predict(probe, masked_latents.astype(np.float64))
    target = saved['target'].astype(np.float64)
    seen_error = np.linalg.norm(saved['prediction'] - target, axis=-1)
    masked_error = np.linalg.norm(pred_masked - target, axis=-1)
    delta = masked_error - seen_error
    horizons = saved['horizon'].astype(int)
    episodes = saved['episode'].astype(str)
    ci = paired_episode_ci(delta, episodes, horizons)
    result = {
        'experiment': 'paired_clear_sighting_seen_vs_red_pixel_masked',
        'warning': 'heuristic red object mask, nearest-neighbor fill alters RGB distribution; unseen target visual masks are not authoritative; candidate sightings not fully human-reviewed',
        'segments': args.segments, 'seen_run': args.seen, 'checkpoint': args.checkpoint,
        'source_hashes': {'segments': sha256(args.segments), 'checkpoint': sha256(args.checkpoint),
                          'probe': sha256(str(Path(args.seen) / 'probe.npz'))},
        'mask': {'type': 'red-pixel-heuristic-inpaint-nearest', 'dilation': args.dilation,
                 'all_observed_prefix_frames_masked': True,
                 'same_observation_end_and_actions_and_probe': True,
                 'review_examples': min(args.review_count, len(records))},
        'n_segments': len(records), 'n_episodes': len(set(episodes)), 'n_rows': len(target),
        'seen_replay_check_max_abs_latent_diff': seen_diff_max,
        'reproduced_saved_probe_max_abs_diff': verify_pred,
        'mean_seen_l2': float(seen_error.mean()), 'mean_masked_l2': float(masked_error.mean()),
        'mean_delta_masked_minus_seen': float(delta.mean()),
        'delta_episode_bootstrap_95ci': ci,
        'seen_by_horizon': report_for_horizon(seen_error, horizons),
        'masked_by_horizon': report_for_horizon(masked_error, horizons),
        'delta_by_horizon': {str(h): {'n': int((horizons == h).sum()),
                                     'mean_delta': float(delta[horizons == h].mean()),
                                     'bootstrap_95ci': ci[str(h)]} for h in HORIZONS},
        'mask_edit_summary': {
            'total_modified_pixels': int(sum(v['pixels_modified'] for v in edited_pixels)),
            'total_frames_modified': int(sum(v['frames_modified'] for v in edited_pixels)),
            'total_red_pixels_remaining': int(sum(v['red_pixels_after'] for v in edited_pixels)),
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / 'metrics.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    (out / 'mask_edits.json').write_text(json.dumps(edited_pixels, indent=2) + '\n')
    np.savez_compressed(out / 'paired_predictions.npz',
                        segment=saved['segment'], episode=saved['episode'], horizon=saved['horizon'],
                        target=target, seen_prediction=saved['prediction'], masked_prediction=pred_masked,
                        seen_error=seen_error, masked_error=masked_error, delta=delta,
                        seen_latent=saved['latent'], masked_latent=masked_latents)
    print('\nSEEN / MASKED -- paired test (same probe, same actions)', flush=True)
    print('Segments:', len(records), 'Episodes:', len(set(episodes)), flush=True)
    print('Seen replay max difference:', seen_diff_max, flush=True)
    print('Overall Seen L2:', f'{seen_error.mean():.4f}', 'Masked L2:', f'{masked_error.mean():.4f}', flush=True)
    print('Horizon     Seen L2    Masked L2   Masked-Seen    Paired episode bootstrap 95% CI', flush=True)
    for h in HORIZONS:
        sel = horizons == h
        print(f'H{h:<10} {seen_error[sel].mean():.4f}     {masked_error[sel].mean():.4f}       {delta[sel].mean():+.4f}       {ci[str(h)]}', flush=True)
    print('Saved:', out, flush=True)


if __name__ == '__main__':
    main()
