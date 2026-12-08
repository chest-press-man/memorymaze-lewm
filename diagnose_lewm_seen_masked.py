import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from diagnose_seen_masked_hidden import inputs, fit_predict, H, BASE
from compare_clear_sighting_seen_masked_fixed import mask_prefix
from memorymaze_lewm.model import load_adapter
from memorymaze_lewm.io import read_json, sha256


def rollout(adapter, images, actions):
    # LeWM uses the last three observed frames at the common observation end.
    n = len(images)
    with torch.inference_mode():
        z0 = np.asarray(adapter.initial_latent(images[-3:]))
        future = np.asarray(adapter.rollout(images[-3:], actions[n-3:n-1].astype(np.float32), actions[n-1:].astype(np.float32)))
    z = np.concatenate([z0[None], future], axis=0)
    if z.shape != (51,192) or not np.isfinite(z).all():
        raise RuntimeError(f'Invalid rollout shape or values: {z.shape}')
    return z


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='artifacts/baseline500_v2/inference.pt')
    p.add_argument('--factory', default=None)
    p.add_argument('--device', default='cpu', choices=['cpu','cuda'])
    p.add_argument('--out', default='runs/lewm_seen_masked_t30_v1')
    p.add_argument('--ours', default='runs/ego_hidden_seen_masked_t30_v1')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(3)
    meta = read_json(str(BASE/'metrics.json'))
    segments = meta['segments']
    if sha256(segments) != meta['source_hashes']['segments']:
        raise RuntimeError('Segment hash mismatch')
    records = read_json(segments)['segments']
    groups = {s:[r for r in records if r['split']==s] for s in ('probe_train','probe_val','test')}
    ep = [{str(r['episode_id']) for r in v} for v in groups.values()]
    if any(ep[i]&ep[j] for i in range(3) for j in range(i)):
        raise RuntimeError('Split leakage')
    adapter = load_adapter(a.checkpoint, a.device, a.factory)
    out = Path(a.out)
    if not a.check_only and out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    data = {}
    for split in (('test',) if a.check_only else ('test','probe_train','probe_val')):
        with np.load(Path(a.ours)/f'{split}.npz',allow_pickle=False) as f:
            ref = {k:f[k].copy() for k in ('segment','episode','target')}
        lookup = {str(s):i for i,s in enumerate(ref['segment'])}
        if len(lookup)!=len(groups[split]) or set(lookup)!={str(r['segment_id']) for r in groups[split]}:
            raise RuntimeError(f'Segment membership mismatch: {split}')
        rows = []
        for n,r in enumerate(groups[split][:3] if a.check_only else groups[split],1):
            images, actions, y = inputs(r)
            sid = str(r['segment_id']); idx = lookup[sid]
            if str(r['episode_id'])!=str(ref['episode'][idx]) or not np.allclose(y,ref['target'][idx],atol=1e-5,rtol=0):
                raise RuntimeError(f'Target mismatch: {sid}')
            z = rollout(adapter, images, actions)
            row = dict(latent=z,target=y,episode=str(r['episode_id']),segment=sid)
            if split=='test':
                changed, areas, _ = mask_prefix(images,meta['mask']['dilation'])
                row['masked_latent'] = rollout(adapter,changed,actions)
                row['last3_modified'] = bool(areas[-3:].any())
            rows.append(row)
            if n%25==0 or n==len(groups[split]) or a.check_only:
                print(f'{split}: {n}/{len(groups[split])}',flush=True)
        data[split] = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    if a.check_only:
        print('CHECK PASSED: baseline adapter, alignment and paired rollout',flush=True); return
    out.mkdir(parents=True,exist_ok=True)
    for s,d in data.items(): np.savez_compressed(out/f'{s}.npz',**d)
    tr,va,te = [data[s] for s in ('probe_train','probe_val','test')]
    unique,inv=np.unique(te['episode'],return_inverse=True)
    rng=np.random.default_rng(42)
    boot=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=2000)
    denom=boot@np.bincount(inv)
    rows=[]; ps_all=[]; pm_all=[]
    for h in range(H):
        xs,xm=te['latent'][:,h],te['masked_latent'][:,h]
        ps,pm,alpha=fit_predict(tr['latent'][:,h],tr['target'][:,h],va['latent'][:,h],va['target'][:,h],xs,xm)
        es=np.linalg.norm(ps-te['target'][:,h],axis=-1); em=np.linalg.norm(pm-te['target'][:,h],axis=-1); delta=em-es
        ci=np.percentile((boot@np.bincount(inv,weights=delta))/denom,[2.5,97.5])
        cosine=(xs*xm).sum(-1)/np.maximum(np.linalg.norm(xs,axis=-1)*np.linalg.norm(xm,axis=-1),1e-12)
        rows.append(dict(feature='latent',horizon=h,seen_l2=es.mean(),masked_l2=em.mean(),delta=delta.mean(),ci_low=ci[0],ci_high=ci[1],paired_rms=np.sqrt(np.mean((xs-xm)**2)),cosine=cosine.mean(),seen_variance=np.var(xs,axis=0,dtype=np.float64).mean(),masked_variance=np.var(xm,axis=0,dtype=np.float64).mean(),alpha=alpha))
        ps_all.append(ps); pm_all.append(pm)
        if h%10==0: print(f'H{h:02} seen={es.mean():.4f} masked={em.mean():.4f} delta={delta.mean():+.4f} CI={ci}',flush=True)
    with open(out/'metrics.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(out/'predictions.npz',latent_seen=np.stack(ps_all,1),latent_masked=np.stack(pm_all,1),target=te['target'],episode=te['episode'],segment=te['segment'])
    (out/'provenance.json').write_text(json.dumps(dict(checkpoint=a.checkpoint,checkpoint_hash=sha256(a.checkpoint),segments=segments,segments_hash=sha256(segments),factory=a.factory,context='last three observed frames at common clear_seen_frame; original recurrent model uses full observed prefix',mask=meta['mask'],probe='same horizon-specific ridge as diagnose_seen_masked_hidden',last3_modified=int(te['last3_modified'].sum())),indent=2))
    print('Saved:',out,flush=True)

if __name__=='__main__': main()
