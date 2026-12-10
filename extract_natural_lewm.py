import argparse, json
from pathlib import Path
import numpy as np
import torch
from memorymaze_lewm.data import cached_episode, normalize_action, preprocess, validate_splits
from memorymaze_lewm.io import sha256
from memorymaze_lewm.model import load_adapter


H = 50
STEPS = np.array([0,10,20,30,40,50])

@torch.inference_mode()
def rollout_lewm(adapter, images, actions):
    n=len(images)
    if n<3 or actions.shape!=(n-1+H,6): raise ValueError('Invalid history')
    initial=images[-3:]; past=actions[n-3:n-1]; future=actions[n-1:]
    z0=adapter.initial_latent(initial)
    return np.concatenate([z0[None],adapter.rollout(initial,past,future)],axis=0)


def inputs(r):
    d = cached_episode(r['path'])
    s,t,n = int(r['obs_start']),int(r['origin']),int(r['obs_len'])
    if not (0<=s<=t and t-s+1==n and 1<=n<=20 and t+H<len(d['image'])):
        raise ValueError(r['segment_id'])
    if np.any(d['reset'][s+1:t+H+1]) or np.any(d['terminal'][s:t+H]):
        raise ValueError('Boundary crossed: '+r['segment_id'])
    v = r['initial_visibility']
    if len(v)!=n or (r['seen_label']==1 and v[-1]!=1) or (r['seen_label']==0 and any(x!=0 for x in v)):
        raise ValueError('Invalid visibility: '+r['segment_id'])
    images=d['image'][s:t+1]
    actions=d['action'][s+1:t+H+1].astype(np.float32)
    y=d['targets_vec'][t+STEPS,int(r['object_id'])].astype(np.float32)
    # Fixed shape baseline. Observed transitions right aligned; only actions through each horizon are supplied.
    acts=np.zeros((len(STEPS),69,6),np.float32)
    if n>1: acts[:,20-n:19]=actions[:n-1]
    for i,h in enumerate(STEPS):
        acts[i,19:19+h]=actions[n-1:n-1+h]
    return images,actions,y,acts.reshape(len(STEPS),-1)


def validate_records(m, splits):
    validate_splits(splits)
    lookup={k:{str(Path(p).resolve()) for p in v} for k,v in splits.items()}
    ids=set(); pairs={}
    for r in m:
        if r['segment_id'] in ids: raise ValueError('Duplicate segment')
        ids.add(r['segment_id'])
        if r['split'] not in ('probe_train','probe_val','test') or str(Path(r['path']).resolve()) not in lookup[r['split']]: raise ValueError('Split mismatch')
        if Path(r['path']).stem!=r['episode_id']: raise ValueError('Episode ID mismatch')
        if r['split']!='test' and r['seen_label']!=1: raise ValueError('Unseen train/val')
        if r['split']=='test': pairs.setdefault(r['pair_id'],[]).append(r)
    for p in pairs.values():
        if len(p)!=2 or {r['seen_label'] for r in p}!={0,1} or len({r['episode_id'] for r in p})!=1 or len({r['obs_len'] for r in p})!=1: raise ValueError('Pair mismatch')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--manifest',required=True); p.add_argument('--splits',required=True); p.add_argument('--out',required=True); p.add_argument('--device',default='cuda'); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    torch.set_num_threads(3)
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    manifest=json.loads(Path(a.manifest).read_text()); rows=manifest['segments']; splits=json.loads(Path(a.splits).read_text())['splits']
    if sha256(a.splits)!=manifest['splits_sha256']: raise ValueError('Split hash mismatch')
    validate_records(rows,splits)
    rows=[r for r in rows if r['obs_len']>=3]
    validate_records(rows,splits)
    out=Path(a.out)
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    adapter=load_adapter(a.checkpoint,a.device)
    if adapter.config['history']!=3: raise ValueError('Expected 3-frame LeWM')
    replay={}
    for n in (3,10,20):
        r=next(r for r in rows if r['obs_len']==n); images,actions,_,_=inputs(r)
        z=rollout_lewm(adapter,images,actions)
        if z.shape!=(51,192) or not np.isfinite(z).all(): raise ValueError('Invalid rollout')
        replay[str(n)]=list(z.shape)
        print('Length',n,'OK',flush=True)
    if a.smoke:
        (out/'smoke.json').write_text(json.dumps({'tested_shapes':replay},indent=2)); return
    for split in ('probe_train','probe_val','test'):
        group=[r for r in rows if r['split']==split]; store={k:[] for k in ('latent','target','actions','episode','segment','pair','label','obs_len')}
        for i,r in enumerate(group,1):
            images,actions,y,acts=inputs(r); z=rollout_lewm(adapter,images,actions)
            if not np.isfinite(z).all(): raise FloatingPointError(r['segment_id'])
            for k,v in zip(store,(z[STEPS],y,acts,r['episode_id'],r['segment_id'],r['pair_id'],r['seen_label'],r['obs_len'])): store[k].append(v)
            if i%100==0 or i==len(group): print(split,i,'/',len(group),flush=True)
        np.savez_compressed(out/f'{split}.npz',horizons=STEPS,**{k:np.asarray(v) for k,v in store.items()})
    (out/'provenance.json').write_text(json.dumps({'checkpoint':a.checkpoint,'checkpoint_sha256':sha256(a.checkpoint),'manifest_sha256':sha256(a.manifest),'splits_sha256':sha256(a.splits),'tested_shapes':replay,'horizons':STEPS.tolist(),'input':'observed RGB + recorded actions only; no length/label/GT as model inputs','observation_policy':'last 3 frames, original obs_len>=3'},indent=2))

if __name__=='__main__': main()
