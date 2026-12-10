import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

SPLITS = ('probe_train', 'probe_val', 'test')
MODELS = {'LeWM': 'runs/lewm_seen_masked_t30_v1', 'Ours': 'runs/ego_hidden_seen_masked_t30_v1'}


def load(root, split):
    with np.load(Path(root)/f'{split}.npz', allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def align(data, ref):
    ids = data['segment'].astype(str)
    lookup = {s:i for i,s in enumerate(ids)}
    assert len(lookup)==len(ids) and set(lookup)==set(ref['segment'].astype(str))
    idx = [lookup[s] for s in ref['segment'].astype(str)]
    d = {k:v[idx] for k,v in data.items()}
    assert np.array_equal(d['episode'], ref['episode'])
    assert np.allclose(d['target'], ref['target'], atol=1e-5, rtol=0)
    return d


def l2(p,y): return np.linalg.norm(p-y, axis=-1)


def predict(x,y,xv,yv,xs,xm,kind):
    x,xv,xs,xm = [np.asarray(v,dtype=np.float64) for v in (x,xv,xs,xm)]
    mean,std=x.mean(0),x.std(0)
    std[std<1e-8]=1
    x,xv,xs,xm=[(v-mean)/std for v in (x,xv,xs,xm)]
    ym=y.mean(0); yc=y-ym
    if kind=='linear':
        kernels=[(None,x@x.T,xv@x.T,xs@x.T,xm@x.T)]
    else:
        ds=[cdist(v,x,'sqeuclidean') for v in (x,xv,xs,xm)]
        positive=ds[0][ds[0]>1e-12]
        median=np.median(positive) if len(positive) else 1.
        kernels=[]
        for mult in (.25,1.,4.):
            gamma=mult/median
            kernels.append((gamma,*(np.exp(-gamma*d) for d in ds)))
    best=None
    for gamma,k,kv,ks,km in kernels:
        eig,u=eigh(k,check_finite=False); rhs=u.T@yc
        alphas=(.01,.1,1.,10.,100.,1000.) if kind=='linear' else (.001,.01,.1,1.,10.)
        for alpha in alphas:
            dual=u@(rhs/(np.maximum(eig,0)+alpha)[:,None])
            score=l2(kv@dual+ym,yv).mean()
            if best is None or score<best[0]:
                best=(score,ks@dual+ym,km@dual+ym,alpha,gamma)
    return best


def action_data(ref, records, h):
    # No future actions past the evaluated horizon. Encode ordered prefix and future,
    # plus counts; padding and lengths distinguish no-op from missing actions.
    result=[]
    for sid in ref['segment'].astype(str):
        past,future=records[sid]
        tail=future[:h]
        result.append(np.r_[past[-2:].ravel(),past.sum(0),len(past),tail.ravel(),tail.sum(0),h])
    return np.stack(result)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--new-run',required=True)
    p.add_argument('--horizons',type=int,nargs='+',default=[0,1,5,10,20,30,40,50])
    p.add_argument('--targets',nargs='+',choices=['initial','future'],default=['initial','future'])
    p.add_argument('--no-action',action='store_true')
    p.add_argument('--linear-only',action='store_true')
    a=p.parse_args(); out=Path(a.out)
    MODELS['DenseMemory']=a.new_run
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    assert all(0<=h<=50 for h in a.horizons)
    data={name:{s:load(root,s) for s in SPLITS} for name,root in MODELS.items()}
    ref=data['Ours']
    for s in SPLITS:
        for name in ('LeWM','DenseMemory'): data[name][s]=align(data[name][s],ref[s])
        assert ref[s]['target'].shape[1:]==(51,2)
    ep=[set(ref[s]['episode'].astype(str)) for s in SPLITS]
    assert all(not ep[i]&ep[j] for i in range(3) for j in range(i))
    print('Split counts:',{s:len(ref[s]['segment']) for s in SPLITS},flush=True)
    records={}
    if not a.no_action:
        from memorymaze_lewm.data import cached_episode
        from memorymaze_lewm.io import read_json, sha256
        meta=read_json('runs/ego_clear_sighting_seen_masked_t30_fixed_v1/metrics.json')
        assert sha256(meta['segments'])==meta['source_hashes']['segments']
        wanted={str(s) for split in SPLITS for s in ref[split]['segment']}
        for r in read_json(meta['segments'])['segments']:
            sid=str(r['segment_id'])
            if sid not in wanted: continue
            d=cached_episode(r['path']); start=int(r['origin'])-2; end=int(r['clear_seen_frame'])
            past=np.asarray(d['action'][start+1:end+1],dtype=np.float64)
            future=np.asarray(d['action'][end+1:end+51],dtype=np.float64)
            assert past.ndim==2 and past.shape[1]==6 and len(past)>=2 and future.shape==(50,6)
            records[sid]=(past.copy(),future.copy())
        assert set(records)==wanted
    tr,va,te=[ref[s] for s in SPLITS]
    unique,inv=np.unique(te['episode'],return_inverse=True)
    rng=np.random.default_rng(42)
    boot=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=2000)
    denom=boot@np.bincount(inv)
    def ci(v): return np.percentile((boot@np.bincount(inv,weights=v))/denom,[2.5,97.5])
    rows=[]; predictions={}
    def report(model,feature,kind,target,h,ps,pm,y,score,alpha,gamma):
        es,em=l2(ps,y),l2(pm,y); delta=em-es; low,high=ci(delta)
        row=dict(model=model,feature=feature,probe=kind,target=target,horizon=h,seen_l2=es.mean(),masked_l2=em.mean(),delta=delta.mean(),ci_low=low,ci_high=high,prediction_gap=l2(ps,pm).mean(),val_l2=score,alpha=alpha,gamma=gamma)
        rows.append(row)
        key=f'{model}_{feature}_{kind}_{target}_H{h}'
        predictions[key+'_seen']=ps; predictions[key+'_masked']=pm
        print(f'{model:12} {feature:7} {kind:6} {target:7} H{h:02} seen={es.mean():.4f} masked={em.mean():.4f} delta={delta.mean():+.4f} gap={row["prediction_gap"]:.4f}',flush=True)
    for h in a.horizons:
        for target in a.targets:
            k=0 if target=='initial' else h
            yt,yv,y=[ref[s]['target'][:,k].astype(np.float64) for s in SPLITS]
            constant=np.repeat(yt.mean(0)[None],len(y),axis=0)
            report('Constant','none','mean',target,h,constant,constant,y,l2(yt.mean(0),yv).mean(),None,None)
            specs=[]
            for model,d in data.items():
                for feature in (('latent','hidden') if 'hidden' in d['probe_train'] else ('latent',)):
                    specs.append((model,feature,d['probe_train'][feature][:,h],d['probe_val'][feature][:,h],d['test'][feature][:,h],d['test']['masked_'+feature][:,h]))
            if records:
                xt,xv,xs=[action_data(ref[s],records,h) for s in SPLITS]
                specs.append(('Action-only','action',xt,xv,xs,xs))
            for model,feature,x,xv,xs,xm in specs:
                for kind in (('linear',) if a.linear_only else ('linear','rbf')):
                    score,ps,pm,alpha,gamma=predict(x,yt,xv,yv,xs,xm,kind)
                    report(model,feature,kind,target,h,ps,pm,y,score,alpha,gamma)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(out/'predictions.npz',**predictions,episode=te['episode'],segment=te['segment'],target=te['target'])
    (out/'provenance.json').write_text(json.dumps(dict(models=MODELS,horizons=a.horizons,targets=a.targets,probe='Seen train, Seen val selection, same weights on Seen and Masked test; RBF kernel ridge is nonlinear',action='last 2 observed actions, full observed action sums/length, ordered future actions through H only and sums; no RGB',bootstrap='episode cluster, 2000 draws',constant='training target mean'),indent=2))
    print('Saved:',out,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=3): main()
