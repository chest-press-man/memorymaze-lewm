"""Find first red detections followed by a clear, sustained sighting.

Uses existing episode splits. All visibility labels are heuristics and require RGB review.
No pretrained model weights, episode files, or existing split definitions are modified.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from memorymaze_lewm.data import cached_episode
from memorymaze_lewm.io import read_json
from memorymaze_lewm.segments import red_id, red_pixels, line_of_sight

SPLITS = 'runs/rlewm_belief_motion_10step/splits.json'
DELAYS = (5, 10, 20)
FUTURE = 50


def find_candidates(d, counts, oid, threshold, max_before, max_detection_to_clear, consecutive):
    """Returns (origin, detection, clear, observation_steps) combinations."""
    n = len(counts)
    vec = d['targets_vec'][:, oid]
    result = []
    # A first detection is a >=12 red-pixel crossing with preceding low-pixel frames.
    for detection in range(3, n - FUTURE):
        if counts[detection] < 12 or counts[detection - 1] > max_before:
            continue
        # Find earliest sustained 'clear' observation within a fixed window.
        clear = None
        upper = min(n - FUTURE, detection + max_detection_to_clear + 1)
        for end in range(detection + consecutive - 1, upper):
            block = counts[end - consecutive + 1:end + 1]
            if len(block) == consecutive and np.all(block >= threshold):
                clear = end
                break
        if clear is None:
            continue
        if not (vec[clear, 1] > 1.2 and abs(vec[clear, 0]) < .45 * vec[clear, 1]):
            continue
        if not line_of_sight(d, clear, oid):
            continue
        for delay in DELAYS:
            origin = clear - delay
            start = origin - 2
            # No red detection before the first-sighting event, including two context frames.
            if start < 0 or start > detection or not np.all(counts[start:detection] <= max_before):
                continue
            if d['reset'][start:clear + FUTURE + 1].any():
                continue
            if d['terminal'][start:clear + FUTURE].any():
                continue
            if not np.isfinite(vec[origin:clear + FUTURE + 1]).all():
                continue
            result.append((origin, detection, clear, delay))
    return result


def choose(candidates, rng, max_per_episode, spacing):
    """One segment per sufficiently separated appearance event; balance H5/H10/H20."""
    items = list(candidates)
    rng.shuffle(items)
    selected = []
    by_delay = Counter()
    while items and len(selected) < max_per_episode:
        item = min(items, key=lambda p: (by_delay[p[3]], p[2]))
        selected.append(item)
        by_delay[item[3]] += 1
        items = [p for p in items if abs(p[2] - item[2]) >= spacing]
    return selected


def save_review(records, dest, sheets_per_split):
    dest.mkdir(parents=True, exist_ok=True)
    for split in ('probe_train', 'probe_val', 'test'):
        subset = [r for r in records if r['split'] == split][:12 * sheets_per_split]
        for begin in range(0, len(subset), 12):
            batch = subset[begin:begin + 12]
            canvas = Image.new('RGB', (870, 128 * len(batch)), 'white')
            pen = ImageDraw.Draw(canvas)
            for row, seg in enumerate(batch):
                d = cached_episode(seg['path'])
                on, clear = seg['first_detected_frame'], seg['clear_seen_frame']
                frames = [seg['origin'], max(seg['origin'], on - 1), on, max(on, clear - 1), clear]
                pen.text((4, 128 * row), f"{seg['segment_id']} det={on} clear={clear} count={seg['clear_red_pixels']}", fill='black')
                for col, t in enumerate(frames):
                    picture = Image.fromarray(d['image'][t]).resize((148, 93), Image.Resampling.NEAREST)
                    canvas.paste(picture, (col * 174, 128 * row + 20))
                    pen.text((col * 174, 128 * row + 114), f't={t}', fill='black')
            canvas.save(dest / f'{split}_{begin//12:03d}.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--thresholds', type=int, nargs='+', default=[12, 30, 50])
    ap.add_argument('--max-pre-red-pixels', type=int, default=0)
    ap.add_argument('--consecutive', type=int, default=2)
    ap.add_argument('--max-detection-to-clear', type=int, default=10)
    ap.add_argument('--max-per-episode', type=int, default=5)
    ap.add_argument('--min-spacing', type=int, default=55)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out-dir', default='data/clear_sighting_v1')
    ap.add_argument('--review-sheets-per-split', type=int, default=4)
    args = ap.parse_args()
    if args.consecutive < 1 or args.max_per_episode < 1:
        raise ValueError('consecutive and max-per-episode must be >= 1')
    if not (0 <= args.max_pre_red_pixels < 12):
        raise ValueError('max-pre-red-pixels must be between 0 and 11')
    if any(t < 12 for t in args.thresholds):
        raise ValueError('threshold must be >= 12')
    root = Path(args.out_dir)
    splits = read_json(SPLITS)['splits']
    rng = np.random.default_rng(args.seed)
    episodes = {}
    for split in ('probe_train', 'probe_val', 'test'):
        for path in splits[split]:
            if path in episodes:
                raise RuntimeError(f'Duplicate episode across splits or entries: {path}')
            d = cached_episode(path)
            episodes[path] = (red_pixels(d['image']), red_id(d))
    for threshold in sorted(set(args.thresholds)):
        outfile = root / f'threshold_{threshold:02d}.json'
        if outfile.exists():
            raise FileExistsError(outfile)
        records = []
        summary = {}
        for split in ('probe_train', 'probe_val', 'test'):
            eligible, available, assigned = 0, Counter(), Counter()
            for path in splits[split]:
                d = cached_episode(path)
                counts, oid = episodes[path]
                possible = find_candidates(d, counts, oid, threshold, args.max_pre_red_pixels,
                                           args.max_detection_to_clear, args.consecutive)
                for delay in {p[3] for p in possible}:
                    available[delay] += 1
                chosen = choose(possible, rng, args.max_per_episode, args.min_spacing)
                if chosen:
                    eligible += 1
                for origin, detected, clear, delay in chosen:
                    assigned[delay] += 1
                    episode_id = Path(path).stem
                    records.append({
                        'path': path, 'episode_id': episode_id,
                        'segment_id': f'{episode_id}:{origin}:clear_{delay}_t{threshold}',
                        'split': split, 'origin': int(origin), 'object_id': int(oid),
                        'first_detected_frame': int(detected),
                        'first_detected_step': int(detected - origin),
                        'clear_seen_frame': int(clear), 'clear_seen_step': int(delay),
                        'observation_end': int(clear),
                        # Compatibility metadata; this now means clear-sighting time.
                        'first_seen_frame': int(clear), 'first_seen_step': int(delay),
                        'red_pixels_first': int(counts[detected]),
                        'clear_red_pixels': int(counts[clear]),
                        'clear_threshold': int(threshold),
                        'consecutive_clear_frames': int(args.consecutive),
                        'max_pre_red_pixels': int(args.max_pre_red_pixels),
                        'rollout_steps': FUTURE,
                        'review_status': 'pending',
                        'visibility_source': 'red pixel heuristic, not ground truth',
                    })
            summary[split] = {
                'source_episodes': len(splits[split]),
                'eligible_episodes': eligible,
                'selected_segments': int(sum(r['split'] == split for r in records)),
                'available_episodes_by_delay': {str(d): available[d] for d in DELAYS},
                'selected_segments_by_delay': {str(d): assigned[d] for d in DELAYS},
            }
        paths = {s: {r['path'] for r in records if r['split'] == s} for s in summary}
        assert all(not paths[a] & paths[b] for a in paths for b in paths if a != b)
        assert len({r['segment_id'] for r in records}) == len(records)
        payload = {
            'purpose': 'clear_sighting_variable_detection_variable_rollout',
            'warning': 'red-pixel heuristic; human RGB review required; same episode may contribute multiple correlated segments',
            'source_splits': SPLITS,
            'params': {**vars(args), 'selected_threshold': threshold},
            'summary': summary, 'segments': records,
        }
        root.mkdir(parents=True, exist_ok=True)
        outfile.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
        print('THRESHOLD', threshold, json.dumps(summary, ensure_ascii=False), 'TOTAL', len(records), flush=True)
        save_review(records, root / f'review_{threshold:02d}', args.review_sheets_per_split)
        print('Saved:', outfile, flush=True)


if __name__ == '__main__':
    main()
