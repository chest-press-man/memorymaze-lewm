import argparse,csv,json
from pathlib import Path
import numpy as np
from train_natural_compare_h0 import load,predict,FEATURES

def main():
    p=argparse.ArgumentParser();p.add_argument('--latents',required=True);p.add_argument('--probe',required=True);p.add_argument('--out',required=True);p.add_argument('--bootstrap',type=int,default=2000);a=p.parse_args()
    root=Path(a.latents); pr=Path(a.probe);out=Path(a.out)
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    d=load(root/'test.npz'); y=d['target'].astype(float); label=d['label']; h=d['horizons']; meta=json.loads((pr/'config.json').read_text())
    if meta['train_horizons'] != h.tolist(): raise ValueError('Probe must include H0 and all evaluated horizons')
    for split in ('probe_train','probe_val'):
        with np.load(root/f'{split}.npz',allow_pickle=False) as f:
            if set(f['episode'])&set(d['episode']): raise ValueError('Episode leakage')
    ids=np.unique(d['pair']); seen=[];unseen=[]
    for pair in ids:
        ix=np.flatnonzero(d['pair']==pair); s=ix[label[ix]==1];u=ix[label[ix]==0]
        if len(s)!=1 or len(u)!=1 or d['episode'][s[0]]!=d['episode'][u[0]] or d['obs_len'][s[0]]!=d['obs_len'][u[0]]: raise ValueError('Invalid matched pair')
        seen.append(s[0]);unseen.append(u[0])
    seen=np.array(seen);unseen=np.array(unseen);ep,inv=np.unique(d['episode'][seen],return_inverse=True); rng=np.random.default_rng(42)
    weights=rng.multinomial(len(ep),np.full(len(ep),1/len(ep)),size=a.bootstrap); counts=np.bincount(inv); denom=weights@counts
    def ci(values):
        sums=np.bincount(inv,weights=values,minlength=len(ep));return np.quantile((weights@sums)/denom,[.025,.975]).tolist()
    preds={'zero':np.zeros_like(y),'mean':np.broadcast_to(meta['mean_coordinate'],y.shape),'horizon_mean':np.broadcast_to(meta['horizon_mean_coordinate'],y.shape)}
    for k in FEATURES:
        if k in meta['features']: preds[k]=predict(load(pr/f'{k}_probe.npz'),d[k])
    # Permute within class, horizon and observation length; preserves marginal predictions. Repeat 20 times.
    shuffle_errors={};shuffle_rng=np.random.default_rng(43)
    for k in ('latent','hidden'):
        if k not in preds: continue
        e=np.zeros(y.shape[:2])
        for rep in range(20):
            for c in (0,1):
                for n in range(1,21):
                    ix=np.flatnonzero((label==c)&(d['obs_len']==n))
                    for j in range(len(h)):
                        perm=shuffle_rng.permutation(ix);e[ix,j]+=np.linalg.norm(preds[k][perm,j]-y[ix,j],axis=-1)/20
        shuffle_errors[k+'_shuffled']=e
    errors={k:np.linalg.norm(v-y,axis=-1) for k,v in preds.items()};errors.update(shuffle_errors)
    rows=[];gaps=[];bins=[]
    for k,e in errors.items():
        for j,hh in enumerate(h):
            delta=e[unseen,j]-e[seen,j];lo,hi=ci(delta)
            r=dict(method=k,horizon=int(hh),seen_l2=float(e[seen,j].mean()),unseen_l2=float(e[unseen,j].mean()),delta=float(delta.mean()),ci_low=lo,ci_high=hi)
            for name in ('zero','mean','horizon_mean','actions'):
                adj=delta-(errors[name][unseen,j]-errors[name][seen,j]);l,u=ci(adj)
                r[f'delta_vs_{name}']=float(adj.mean());r[f'delta_vs_{name}_low']=l;r[f'delta_vs_{name}_high']=u
            gaps.append(r)
            for c in (1,0):
                ix=np.flatnonzero(label==c); l2=e[ix,j];row=dict(method=k,horizon=int(hh),seen_label=c,n=len(ix),mean_l2=float(l2.mean()),prediction_variance=None,target_variance=float(np.var(y[ix,j],axis=0).sum()),r2=None)
                if k in preds:
                    pp=preds[k][ix,j];yy=y[ix,j];row['prediction_variance']=float(np.var(pp,axis=0).sum());ss=np.square(yy-yy.mean(0)).sum();row['r2']=float(1-np.square(pp-yy).sum()/ss) if ss else None
                rows.append(row)
            for l,u in ((1,2),(3,5),(6,10),(11,15),(16,20)):
                mask=(d['obs_len'][seen]>=l)&(d['obs_len'][seen]<=u)
                if mask.any(): bins.append(dict(method=k,horizon=int(hh),obs_bin=f'{l}-{u}',pairs=int(mask.sum()),seen_l2=float(e[seen[mask],j].mean()),unseen_l2=float(e[unseen[mask],j].mean()),delta=float(delta[mask].mean())))
    for name,rr in [('metrics',rows),('gaps',gaps),('by_obs_len',bins)]:
        with (out/f'{name}.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    np.savez_compressed(out/'predictions.npz',target=y,label=label,episode=d['episode'],segment=d['segment'],pair=d['pair'],obs_len=d['obs_len'],horizons=h,**{f'pred_{k}':v for k,v in preds.items()},**{f'error_{k}':v for k,v in errors.items()})
    (out/'summary.json').write_text(json.dumps({'pairs':len(ids),'episodes':len(ep),'bootstrap':a.bootstrap,'unit':'source episode, matched pairs, segment-weighted mean','h0':'included in shared probe training and validation','shuffle':'20 permutations within label/length/horizon; may include same episode','gaps':gaps},indent=2))
    for r in gaps:
        if r['horizon']==50: print(r['method'], 'seen',round(r['seen_l2'],4),'unseen',round(r['unseen_l2'],4),'delta',round(r['delta'],4),'CI',r['ci_low'],r['ci_high'],flush=True)

if __name__=='__main__': main()
