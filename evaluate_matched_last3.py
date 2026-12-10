import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '3')
os.environ.setdefault('MKL_NUM_THREADS', '3')
import numpy as np
import torch
from scipy.linalg import eigh

from compare_clear_sighting_seen_masked_fixed import mask_prefix
from evaluate_observed_prefix import rollout_with_prefix
from memorymaze_lewm.data import cached_episode
from memorymaze_lewm.io import read_json, sha256
from rlewm_belief_10step.adapter import build_adapter

BASE = Path('runs/ego_clear_sighting_seen_masked_t30_fixed_v1')
H = 51
ALPHAS = np.array([0.01, 0.1, 1., 10., 100., 1000.])


def capture(adapter, images, actions):
    states = []
    def hook(module, inputs, output):
        states.append(output.detach().cpu().numpy()[0].copy())
    handle = adapter.model.memory.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            z = np.asarray(rollout_with_prefix(adapter, images, actions))
    finally:
        handle.remove()
    expected = len(images) - 1 + 50
    if len(states) != expected or z.shape != (H, 192):
        raise RuntimeError(f'Unexpected rollout: {len(states)} GRU calls (expected {expected}), z={z.shape}')
    hidden = np.stack(states[-H:])
    if hidden.shape != (H, adapter.model.hidden_dim):
        raise RuntimeError(f'Unexpected hidden shape: {hidden.shape}')
    if not np.isfinite(z).all() or not np.isfinite(hidden).all():
        raise RuntimeError('Nonfinite representations')
    return z, hidden


def inputs(rec):
    d = cached_episode(rec['path'])
    start = int(rec['origin']) - 2
    end = int(rec['clear_seen_frame'])
    if start < 0 or end + 50 >= min(len(d['image']), len(d['action'])):
        raise RuntimeError(f'Out of bounds: {rec["segment_id"]}')
    images = np.asarray(d['image'][start:end+1])
    actions = np.asarray(d['action'][start+1:end+51])
    y = np.asarray(d['targets_vec'][end:end+51, int(rec['object_id'])])
    if len(images) < 3 or len(actions) != len(images)-1+50 or y.shape != (H, 2):
        raise RuntimeError('Input alignment mismatch')
    return images, actions, y


def fit_predict(x, y, xv, yv, xs, xm):
    # Standardized linear ridge; fit only Seen train, tune only Seen validation.
    x, y, xv, yv, xs, xm = [np.asarray(a, dtype=np.float64) for a in (x,y,xv,yv,xs,xm)]
    mean, std = x.mean(0), x.std(0)
    std[std < 1e-8] = 1.
    x, xv, xs, xm = [(a-mean)/std for a in (x,xv,xs,xm)]
    ym = y.mean(0)
    # One eigendecomposition per horizon; dual when samples < features.
    if x.shape[0] <= x.shape[1]:
        eig, u = eigh(x @ x.T, check_finite=False)
        rhs = u.T @ (y-ym)
        def weights(a):
            return x.T @ (u @ (rhs / (np.maximum(eig,0)+a)[:,None]))
    else:
        eig, u = eigh(x.T @ x, check_finite=False)
        rhs = u.T @ (x.T @ (y-ym))
        def weights(a):
            return u @ (rhs / (np.maximum(eig,0)+a)[:,None])
    scores = [np.linalg.norm(xv @ weights(a)+ym-yv, axis=-1).mean() for a in ALPHAS]
    alpha = ALPHAS[np.argmin(scores)]
    w = weights(alpha)
    return xs @ w+ym, xm @ w+ym, float(alpha)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--out', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(3)
    meta = read_json(str(BASE/'metrics.json'))
    checkpoint, segments = args.checkpoint, meta['segments']
    for key, path in [('segments',segments)]:
        if sha256(path) != meta['source_hashes'][key]:
            raise RuntimeError(f'{key} hash differs from original experiment')
    records = read_json(segments)['segments']
    groups = {s:[r for r in records if r['split']==s] for s in ('probe_train','probe_val','test')}
    print('Split counts:', {k:len(v) for k,v in groups.items()}, flush=True)
    if not all(groups.values()):
        raise RuntimeError(f'Missing split; available: {sorted(set(r["split"] for r in records))}')
    episode_sets = [{str(r['episode_id']) for r in v} for v in groups.values()]
    if any(episode_sets[i] & episode_sets[j] for i in range(3) for j in range(i)):
        raise RuntimeError('Episode leakage across probe splits')
    with np.load(BASE/'paired_predictions.npz', allow_pickle=False) as f:
        saved = {k:f[k].copy() for k in f.files}
    ids = saved['segment'].astype(str)
    if len(groups['test']) != meta['n_segments'] or set(ids) != {str(r['segment_id']) for r in groups['test']}:
        raise RuntimeError('Test segment membership differs')
    if Path(checkpoint).resolve() == Path(meta['checkpoint']).resolve() and sha256(checkpoint) != meta['source_hashes']['checkpoint']:
        raise RuntimeError('Original model checkpoint hash mismatch')
    adapter = build_adapter(torch.load(checkpoint,map_location='cpu',weights_only=False),args.device)
    out = Path(args.out)
    if not args.check_only and out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    data = {}
    last3_modified = []
    for split in (('test',) if args.check_only else ('test','probe_train','probe_val')):
        rows = groups[split][:3] if args.check_only else groups[split]
        with np.load(Path('runs/ego_hidden_seen_masked_t30_v1')/f'{split}.npz',allow_pickle=False) as f:
            ref={k:f[k].copy() for k in ('segment','episode','target')}
        lookup={str(s):i for i,s in enumerate(ref['segment'])}
        if set(lookup)!={str(r['segment_id']) for r in groups[split]}: raise RuntimeError('Segment membership mismatch')
        zs, hs, ys, zm, hm, eps, sids = [],[],[],[],[],[],[]
        for n,r in enumerate(rows,1):
            images, actions, y = inputs(r)
            idx0=lookup[str(r['segment_id'])]
            if str(ref['episode'][idx0])!=str(r['episode_id']) or not np.allclose(y,ref['target'][idx0],atol=1e-5,rtol=0): raise RuntimeError('Target alignment mismatch')
            last_actions = actions[-52:]
            if last_actions.shape != (52, 6):
                raise RuntimeError(f'Invalid last3 action shape: {last_actions.shape}')
            z,h = capture(adapter,images[-3:],last_actions)
            if split == 'test':
                changed, areas, _ = mask_prefix(images, meta['mask']['dilation'])
                if not areas.any():
                    raise RuntimeError('No pixels masked')
                last3_modified.append(bool(areas[-3:].any()))
                zmask,hmask = capture(adapter,changed[-3:],last_actions)
                idx = np.flatnonzero(ids==str(r['segment_id']))
                horizons = saved['horizon'][idx].astype(int)
                for key, actual in [('target',y)]:
                    diff = np.max(np.abs(saved[key][idx]-actual[horizons]))
                    if diff > 1e-4:
                        raise RuntimeError(f'Replay mismatch {key}: {diff} at {r["segment_id"]}')
                zm.append(zmask); hm.append(hmask)
            zs.append(z); hs.append(h); ys.append(y)
            eps.append(str(r['episode_id'])); sids.append(str(r['segment_id']))
            if n%25==0 or n==len(rows):
                print(f'{split}: {n}/{len(rows)}',flush=True)
        data[split] = dict(latent=np.stack(zs), hidden=np.stack(hs), target=np.stack(ys), episode=np.array(eps), segment=np.array(sids))
        if split=='test':
            data[split].update(masked_latent=np.stack(zm),masked_hidden=np.stack(hm),last3_modified=np.array(last3_modified))
    print('Test last3 modified:', sum(last3_modified), '/', len(last3_modified), flush=True)
    if args.check_only:
        print('CHECK PASSED: target alignment and new model paired rollout.',flush=True)
        return
    out.mkdir(parents=True,exist_ok=True)
    for split,d in data.items():
        np.savez_compressed(out/f'{split}.npz',**d)
    tr,va,te = [data[s] for s in ('probe_train','probe_val','test')]
    rows=[]
    unique, inv = np.unique(te['episode'],return_inverse=True)
    counts=np.bincount(inv)
    rng=np.random.default_rng(42)
    bootstrap=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=2000)
    denom=bootstrap@counts
    pred_data={}
    for feature in ('latent','hidden'):
        ps_all,pm_all=[],[]
        for k in range(H):
            xs,xm=te[feature][:,k],te['masked_'+feature][:,k]
            ps,pm,a=fit_predict(tr[feature][:,k],tr['target'][:,k],va[feature][:,k],va['target'][:,k],xs,xm)
            es=np.linalg.norm(ps-te['target'][:,k],axis=-1)
            em=np.linalg.norm(pm-te['target'][:,k],axis=-1)
            delta=em-es
            ci=np.percentile((bootstrap@np.bincount(inv,weights=delta))/denom,[2.5,97.5])
            cosine=(xs*xm).sum(-1)/np.maximum(np.linalg.norm(xs,axis=-1)*np.linalg.norm(xm,axis=-1),1e-12)
            rows.append(dict(feature=feature,horizon=k,seen_l2=es.mean(),masked_l2=em.mean(),delta=delta.mean(),ci_low=ci[0],ci_high=ci[1],paired_rms=np.sqrt(np.mean((xs-xm)**2)),cosine=cosine.mean(),seen_variance=np.var(xs,axis=0,dtype=np.float64).mean(),masked_variance=np.var(xm,axis=0,dtype=np.float64).mean(),alpha=a))
            ps_all.append(ps); pm_all.append(pm)
            if k%10==0 or k==50:
                print(f'{feature:6} H{k:02} seen={es.mean():.4f} masked={em.mean():.4f} delta={delta.mean():+.4f} CI={ci}',flush=True)
        pred_data[feature+'_seen']=np.stack(ps_all,axis=1)
        pred_data[feature+'_masked']=np.stack(pm_all,axis=1)
    with open(out/'metrics.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(out/'predictions.npz',**pred_data,target=te['target'],segment=te['segment'],episode=te['episode'])
    (out/'provenance.json').write_text(json.dumps(dict(source=str(BASE),source_hashes={'segments':sha256(segments),'checkpoint':sha256(checkpoint)},checkpoint=checkpoint,mask=meta['mask'],probe='per-horizon standardized ridge; Seen train/validation only; same weights for paired test',alphas=ALPHAS.tolist(),context='last three observed frames at common clear_seen_frame; mask full prefix then slice as LeWM baseline',last3_modified=int(sum(last3_modified)),h0_hidden='after two observed transitions; last RGB enters GRU in H1 update'),indent=2))
    print('Saved:',out,flush=True)

if __name__=='__main__':
    main()
