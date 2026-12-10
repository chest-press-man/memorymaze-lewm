import argparse,json
from pathlib import Path
import numpy as np

FEATURES=('latent','hidden','actions')
ALPHAS=(0.,1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1.,10.)

def load(path):
    with np.load(path,allow_pickle=False) as f: return {k:f[k] for k in f.files}

def predict(p,x): return ((x-p['mean'])/p['std'])@p['weight']+p['bias']

def fit(x,y,xv,yv):
    x=x.astype(np.float64); y=y.astype(np.float64); xv=xv.astype(np.float64)
    mean=x.mean(0); std=x.std(0); std=np.where(std>1e-8,std,1.)
    x=(x-mean)/std; xv=(xv-mean)/std; bias=y.mean(0); yc=y-bias
    c=x.T@x/len(x); b=x.T@yc/len(x); eig,v=np.linalg.eigh(c); eig=np.maximum(eig,0); vb=v.T@b
    best=None; scores={}
    for alpha in ALPHAS:
        den=eig+alpha; inv=np.divide(1.,den,out=np.zeros_like(den),where=den>1e-10)
        w=v@(vb*inv[:,None]); err=float(np.linalg.norm(xv@w+bias-yv,axis=1).mean()); scores[str(alpha)]=err
        if best is None or err<best[0]: best=(err,alpha,w)
    return dict(mean=mean,std=std,bias=bias,weight=best[2]),dict(alpha=best[1],val_mean_l2=best[0],grid=scores)

def main():
    p=argparse.ArgumentParser();p.add_argument('--latents',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    root=Path(a.latents); out=Path(a.out)
    if not (root/'provenance.json').is_file(): raise RuntimeError('Extraction not complete')
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    tr,va=[load(root/f'{s}.npz') for s in ('probe_train','probe_val')]
    for d in (tr,va):
        if not np.all(d['label']==1) or not np.array_equal(d['horizons'],[0,10,20,30,40,50]): raise ValueError('Expected Seen only, fixed horizons')
    if set(tr['episode'])&set(va['episode']): raise ValueError('Episode leakage')
    y=tr['target'][:,:].reshape(-1,2);yv=va['target'][:,:].reshape(-1,2)
    meta={'train_segments':len(tr['label']),'val_segments':len(va['label']),'train_rows':len(y),'train_horizons':[0,10,20,30,40,50],'selection':'Seen validation mean L2, shared ridge per feature','mean_coordinate':y.mean(0).tolist(),'horizon_mean_coordinate':tr['target'].mean(0).tolist(),'features':{}}
    for k in FEATURES:
        if k not in tr: continue
        x=tr[k][:,:].reshape(-1,tr[k].shape[-1]); xv=va[k][:,:].reshape(-1,va[k].shape[-1]); params,info=fit(x,y,xv,yv)
        np.savez(out/f'{k}_probe.npz',**params);meta['features'][k]=info;print(k,info,flush=True)
    (out/'config.json').write_text(json.dumps(meta,indent=2))

if __name__=='__main__': main()
