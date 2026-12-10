import argparse, json
from pathlib import Path
import numpy as np
import torch
from memorymaze_lewm.data import cached_episode, normalize_action, preprocess, validate_splits
from memorymaze_lewm.io import sha256
from rlewm_belief_10step.adapter import build_adapter
from evaluate_observed_prefix import rollout_with_prefix

H = 50
STEPS = np.array([0,10,20,30,40,50])

@torch.inference_mode()
def rollout_variable(adapter, images, actions):
    n = len(images)
    if not 1 <= n <= 20 or actions.shape != (n-1+H,6):
        raise ValueError('Invalid observation/action lengths')
    model = adapter.model
    pixels = preprocess(images, adapter.config['image_size']).unsqueeze(0).to(adapter.device)
    observed = model.encode({'pixels': pixels})['emb']
    raw = torch.from_numpy(normalize_action(actions, adapter.stats)).unsqueeze(0).to(adapter.device)
    a = model.action_encoder(raw)
    hidden = model.initial_memory(1, observed.device, observed.dtype)
    for i in range(n-1):
        hidden = model.memory_step(observed[:,i], a[:,i], hidden)
    current = observed[:,-1]
    zs, hs = [current[0]], [hidden[0]]
    for k in range(H):
        current, hidden = model.predict_with_belief(current,a[:,n-1+k],hidden)
        zs.append(current[0]); hs.append(hidden[0])
    return torch.stack(zs).float().cpu().numpy(), torch.stack(hs).float().cpu().numpy()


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
    out=Path(a.out)
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    adapter=build_adapter(torch.load(a.checkpoint,map_location='cpu',weights_only=False),a.device)
    # Confirm lengths 1,2,3,20 and replay against the old function for lengths >=3.
    replay={}
    for n in (1,2,3,10,20):
        r=next(r for r in rows if r['obs_len']==n); images,actions,_,_=inputs(r)
        z,h=rollout_variable(adapter,images,actions)
        if z.shape!=(51,192) or h.shape!=(51,adapter.model.hidden_dim) or not np.isfinite(z).all() or not np.isfinite(h).all(): raise ValueError('Invalid rollout')
        if n==1 and np.any(h[0]!=0): raise ValueError('Expected zero initial hidden')
        if n>=3:
            old=rollout_with_prefix(adapter,images,actions); diff=float(np.max(np.abs(old-z))); replay[str(n)]=diff
            if diff>1e-4: raise RuntimeError(f'Replay mismatch {n}: {diff}')
        print('Length',n,'OK',flush=True)
    print('Replay:',replay,flush=True)
    if a.smoke:
        (out/'smoke.json').write_text(json.dumps({'replay_max_abs':replay,'tested_lengths':[1,2,3,10,20]},indent=2)); return
    for split in ('probe_train','probe_val','test'):
        group=[r for r in rows if r['split']==split]; store={k:[] for k in ('latent','hidden','target','actions','episode','segment','pair','label','obs_len')}
        for i,r in enumerate(group,1):
            images,actions,y,acts=inputs(r); z,h=rollout_variable(adapter,images,actions)
            if not np.isfinite(z).all() or not np.isfinite(h).all(): raise FloatingPointError(r['segment_id'])
            for k,v in zip(store,(z[STEPS],h[STEPS],y,acts,r['episode_id'],r['segment_id'],r['pair_id'],r['seen_label'],r['obs_len'])): store[k].append(v)
            if i%100==0 or i==len(group): print(split,i,'/',len(group),flush=True)
        np.savez_compressed(out/f'{split}.npz',horizons=STEPS,**{k:np.asarray(v) for k,v in store.items()})
    (out/'provenance.json').write_text(json.dumps({'checkpoint':a.checkpoint,'checkpoint_sha256':sha256(a.checkpoint),'manifest_sha256':sha256(a.manifest),'splits_sha256':sha256(a.splits),'replay_max_abs':replay,'horizons':STEPS.tolist(),'input':'observed RGB + recorded actions only; no length/label/GT as model inputs','hidden_h0':'state before first blind transition; zero for 1 frame'},indent=2))

if __name__=='__main__': main()
