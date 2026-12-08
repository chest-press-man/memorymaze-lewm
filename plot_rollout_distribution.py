import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist


def load(path):
    with np.load(path, allow_pickle=False) as f:
        required = {'latent', 'segment', 'horizon', 'target', 'episode', 'source_step', 'object_id'}
        if not required.issubset(f.files):
            raise ValueError(f'{path}: missing {required-set(f.files)}; keys={f.files}')
        z = np.asarray(f['latent'], dtype=np.float64)
        h = f['horizon'].astype(int)
        s = f['segment'].astype(str)
        keys = [(str(a), int(b)) for a,b in zip(s,h)]
        if len(set(keys)) != len(keys) or z.ndim != 2 or z.shape[1] != 192 or not np.isfinite(z).all():
            raise ValueError(f'Invalid rows or latent in {path}')
        target, episode, step, obj = (f[k] for k in ('target', 'episode', 'source_step', 'object_id'))
        return {k: (z[i], target[i].copy(), str(episode[i]), int(step[i]), int(obj[i])) for i,k in enumerate(keys)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--baseline', required=True)
    p.add_argument('--ours', required=True)
    p.add_argument('--out', default='runs/latent_distribution_comparison_v1')
    a = p.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    b,o = load(a.baseline),load(a.ours)
    if set(b) != set(o):
        raise ValueError(f'Segment/horizon mismatch: baseline-only={len(set(b)-set(o))}, ours-only={len(set(o)-set(b))}')
    ids = sorted({k[0] for k in b})
    for s in ids:
        for h in range(51):
            k=(s,h)
            if k not in b or b[k][2:] != o[k][2:] or not np.allclose(b[k][1],o[k][1],rtol=0,atol=1e-6):
                raise ValueError(f'Membership/target mismatch: {k}')
    if len(b) != len(ids)*51:
        raise ValueError('Unexpected horizon rows')
    if len(ids) < 2:
        raise ValueError('At least two matched segments required')
    out.mkdir(parents=True, exist_ok=True)
    print('Matched segments:',len(ids),flush=True)
    models = {'LeWM':np.stack([[b[s,h][0] for s in ids] for h in range(51)]), 'Ours':np.stack([[o[s,h][0] for s in ids] for h in range(51)])}
    hs=[0,10,20,30,40,50]
    fig,axes=plt.subplots(2,6,figsize=(18,6.5),layout='constrained')
    stats={}
    for i,(name,z) in enumerate(models.items()):
        # One H0-fitted basis per model, fixed across all horizons.
        mu=z[0].mean(0)
        _,sv,v=np.linalg.svd(z[0]-mu,full_matrices=False)
        xy=(z-mu)@v[:2].T
        # Common axis range across horizons within a model.
        low=xy.min(axis=(0,1)); high=xy.max(axis=(0,1)); mid=(low+high)/2
        span=max(float((high-low).max())*0.55,1e-8)
        for j,h in enumerate(hs):
            ax=axes[i,j]; ax.scatter(xy[h,:,0],xy[h,:,1],s=9,alpha=.55)
            ax.set(xlim=(mid[0]-span,mid[0]+span),ylim=(mid[1]-span,mid[1]+span),aspect='equal',title=f'H{h}')
            if j==0: ax.set_ylabel(f'{name}\nPC2')
            if i==1: ax.set_xlabel('PC1')
        print(name,'H0 PCA explained fraction:',float((sv[:2]**2).sum()/(sv**2).sum()),flush=True)
        rows=[]
        for h,x in enumerate(z):
            eigen=np.linalg.svd(x-x.mean(0),compute_uv=False)**2/len(x)
            total=eigen.sum(); prob=eigen[eigen>0]/total if total>0 else np.array([])
            rows.append([total,np.linalg.norm(x,axis=1).mean(),pdist(x).mean(),np.exp(-(prob*np.log(prob)).sum()) if total>0 else 0])
        stats[name]=np.asarray(rows)
    fig.suptitle('Latent distribution across rollout (model-specific H0 PCA; fixed axes per row)')
    fig.savefig(out/'pca_rollout.png',dpi=220); plt.close(fig)
    labels=['Total variance','Mean latent norm','Mean pairwise distance','Effective rank']
    for normalized in (False,True):
        fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
        for j,ax in enumerate(axes.flat):
            for name,rows in stats.items():
                y=rows[:,j]
                if normalized: y=y/y[0]*100 if y[0]>0 else np.full_like(y,np.nan)
                ax.plot(range(51),y,label=name)
            ax.set(title=labels[j],xlabel='Rollout horizon',ylabel='% of H0' if normalized else labels[j]); ax.grid(alpha=.2); ax.legend()
        fig.savefig(out/('distribution_normalized.png' if normalized else 'distribution_raw.png'),dpi=220); plt.close(fig)
    with (out/'distribution_metrics.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['model','horizon','variance','norm','pairwise_distance','effective_rank'])
        for name,rows in stats.items():
            for h,row in enumerate(rows): w.writerow([name,h,*row])
    print('Saved:',out)

if __name__=='__main__': main()
