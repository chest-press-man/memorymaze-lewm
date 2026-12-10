import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from memorymaze_lewm.data import cached_episode, validate_splits
from memorymaze_lewm.segments import red_id, red_pixels, line_of_sight
from memorymaze_lewm.seen_probe import ball_window_pixels, RED_MIN, STRICT_MIN, STRICT_DIST
from memorymaze_lewm.io import sha256

H = 50
SPLITS = ('probe_train', 'probe_val', 'test')


def visibility(d):
    oid = red_id(d)
    v = d['targets_vec'][:, oid]
    x, y = np.abs(v[:, 0]), v[:, 1]
    dist = np.linalg.norm(v, axis=-1)
    count = red_pixels(d['image'])
    los = np.array([line_of_sight(d, t, oid) for t in range(len(v))])
    shown = (count >= RED_MIN) & (y > .1) & (x < y + .3) & los & (dist <= STRICT_DIST)
    for t in np.flatnonzero(shown):
        shown[t] = ball_window_pixels(d['image'][t], v[t]) >= STRICT_MIN
    hidden = ~los | (y < -.3) | (x > 2 * np.maximum(y, 0) + .5)
    return np.where(shown, 1, np.where(hidden, 0, -1)), dist, oid


def events(vis, reset, terminal, gap):
    armed = True
    hidden_run = 0
    for t, v in enumerate(vis):
        if reset[t] or (t and terminal[t-1]):
            armed, hidden_run = True, 0
        if v == 1:
            if armed:
                yield t
            armed, hidden_run = False, 0
        elif v == 0:
            hidden_run += 1
            if hidden_run >= gap:
                armed = True
        else:
            hidden_run = 0


def episode(path, split, args):
    d = cached_episode(path)
    vis, dist, oid = visibility(d)
    n = len(vis)
    eid = Path(path).stem
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f'{args.seed}:{eid}'.encode()).digest()[:8], 'little'))
    reset = np.asarray(d['reset']).reshape(n, -1).any(1)
    terminal = np.asarray(d['terminal']).reshape(n, -1).any(1)
    rp = np.r_[0, np.cumsum(reset)]
    tp = np.r_[0, np.cumsum(terminal)]
    hiddenp = np.r_[0, np.cumsum(vis != 0)]
    seenp = np.r_[0, np.cumsum(vis == 1)]
    origins = np.arange(19, n-H)
    # Reset-free full observation and future rollout, for any sampled length.
    origins = origins[(rp[origins+H+1]-rp[origins-18] == 0) & (tp[origins+H]-tp[origins-19] == 0)]
    allowed = set(origins.tolist())
    candidates = [t for t in events(vis, reset, terminal, args.hidden_gap) if t in allowed]
    rng.shuffle(candidates)
    chosen, negative_used = [], []
    records = []
    for t in candidates:
        if any(abs(t-u) < args.min_gap for u in chosen):
            continue
        length = int(rng.integers(1, 21))
        start = t-length+1
        def record(o, label, pair):
            s = o-length+1
            return dict(segment_id=f'{eid}:{o}:{length}:{label}', episode_id=eid, path=str(path), split=split,
                        origin=int(o), obs_start=int(s), obs_len=length, object_id=oid, seen_label=label,
                        pair_id=pair, initial_visibility=vis[s:o+1].tolist(),
                        prior_confirmed_seen=bool(seenp[s]), episode_prefix_all_hidden=bool(hiddenp[o+1]==0),
                        distance_h0=float(dist[o]), distance_h50=float(dist[o+H]),
                        future_distance=[float(dist[o+h]) for h in (10,20,30,40,50)],
                        review_status='auto_candidate')
        pair = f'{eid}:{t}:{length}'
        if split == 'test':
            pool = origins[(hiddenp[origins+1]-hiddenp[origins-length+1])==0]
            if args.episode_unseen:
                pool = pool[hiddenp[pool+1]==0]
            if negative_used:
                pool = pool[np.min(np.abs(pool[:,None]-np.array(negative_used)[None,:]),axis=1)>=args.min_gap]
            if not len(pool):
                continue
            dd = np.abs(dist[pool]-dist[t])
            pool = pool[dd <= args.distance_caliper]
            if not len(pool):
                continue
            # Match H0 distance first, then temporal proximity; never use model outputs.
            score = np.abs(dist[pool]-dist[t]) + .001*np.abs(pool-t)
            u = int(pool[np.argmin(score)])
            negative_used.append(u)
            records.append(record(u, 0, pair))
        records.append(record(t, 1, pair))
        chosen.append(t)
    return records, len(candidates)


def review(records, out, seed):
    rng = np.random.default_rng(seed)
    for label in (0,1):
        pool = [r for r in records if r['split']=='test' and r['seen_label']==label]
        if not pool: continue
        selected = rng.choice(len(pool), size=min(20,len(pool)), replace=False)
        for i in selected:
            r = pool[int(i)]
            d = cached_episode(r['path'])
            frames = range(r['obs_start'],r['origin']+1)
            canvas = Image.new('RGB',(640, 110*((r['obs_len']+7)//8)+30),'white')
            draw = ImageDraw.Draw(canvas)
            draw.text((3,3),r['segment_id'],fill='black')
            for j,t in enumerate(frames):
                x,y=(j%8)*80,30+(j//8)*110
                canvas.paste(Image.fromarray(d['image'][t]).resize((80,80),Image.Resampling.NEAREST),(x,y))
                draw.text((x,y+82),f'{t}: {r["initial_visibility"][j]}',fill='black')
            canvas.save(out/f'{r["segment_id"].replace(":","_")}.png')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--splits', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--min-gap', type=int, default=20)
    p.add_argument('--hidden-gap', type=int, default=5)
    p.add_argument('--distance-caliper', type=float, default=1.0)
    p.add_argument('--episode-unseen', action='store_true')
    p.add_argument('--max-episodes', type=int, default=0, help='Smoke test only; 0 uses all episodes')
    a=p.parse_args()
    splits=json.loads(Path(a.splits).read_text())['splits'];validate_splits(splits)
    out=Path(a.out)
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    records=[]; event_counts=Counter()
    for split in SPLITS:
        paths=splits[split][:a.max_episodes or None]
        for i,path in enumerate(paths,1):
            rows, n=episode(path,split,a);records.extend(rows);event_counts[split]+=n
            if i%25==0 or i==len(paths): print(split,i,'/',len(paths),'segments',sum(r['split']==split for r in records),flush=True)
    qc={}
    for split in SPLITS:
        for label in (0,1):
            rows=[r for r in records if r['split']==split and r['seen_label']==label]
            if not rows: continue
            qc[f'{split}:{label}']=dict(segments=len(rows),episodes=len({r['episode_id'] for r in rows}),
                obs_len=dict(sorted(Counter(r['obs_len'] for r in rows).items())),
                mean_distance_h0=float(np.mean([r['distance_h0'] for r in rows])),
                mean_distance_h50=float(np.mean([r['distance_h50'] for r in rows])),
                mean_future_distance=np.mean([r['future_distance'] for r in rows],axis=0).tolist(),
                episode_prefix_all_hidden=sum(r['episode_prefix_all_hidden'] for r in rows),
                prior_confirmed_seen=sum(r['prior_confirmed_seen'] for r in rows))
    pairs={}
    for r in records:
        if r['split']=='test': pairs.setdefault(r['pair_id'],[]).append(r)
    assert all(len(v)==2 and {r['seen_label'] for r in v}=={0,1} and len({r['obs_len'] for r in v})==1 for v in pairs.values())
    meta=dict(config=vars(a),splits_sha256=sha256(a.splits),event_counts=dict(event_counts),qc=qc,
              warning='Automatic heuristic candidates, not human-reviewed; episode history outside observation is not provided to model. Test pairs match H0 distance only within caliper.')
    (out/'manifest.json').write_text(json.dumps(dict(meta,segments=records),indent=2))
    (out/'qc.json').write_text(json.dumps(meta,indent=2))
    (out/'review').mkdir(exist_ok=True);review(records,out/'review',a.seed)
    print(json.dumps(meta,indent=2),flush=True)

if __name__=='__main__': main()
