import argparse,csv
from pathlib import Path
import numpy as np
from train_natural_compare_h0 import load

def main():
    p=argparse.ArgumentParser();p.add_argument('--lewm',required=True);p.add_argument('--dense',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    l,d=[load(Path(x)/'predictions.npz') for x in (a.lewm,a.dense)]
    for k in ('segment','episode','pair','label','obs_len','horizons','target'):
        if not np.array_equal(l[k],d[k]): raise ValueError(k)
    ids=np.unique(l['pair']);s=[];u=[]
    for pair in ids:
        ix=np.flatnonzero(l['pair']==pair);s.append(ix[l['label'][ix]==1].item());u.append(ix[l['label'][ix]==0].item())
    s,u=np.array(s),np.array(u);ep,inv=np.unique(l['episode'][s],return_inverse=True)
    w=np.random.default_rng(42).multinomial(len(ep),np.full(len(ep),1/len(ep)),size=2000);den=w@np.bincount(inv)
    def stats(x):
        lo,hi=np.quantile((w@np.bincount(inv,weights=x,minlength=len(ep)))/den,[.025,.975]);return [float(x.mean()),float(lo),float(hi)]
    rows=[]
    for j,h in enumerate(l['horizons']):
        for k in ('latent','hidden'):
            x=l['error_latent'][:,j];y=d['error_'+k][:,j]
            rows.append([int(h),k,len(s),float(x[s].mean()),float(y[s].mean()),float(x[u].mean()),float(y[u].mean()),*stats(x[s]-y[s]),*stats(x[u]-y[u]),*stats((y[u]-y[s])-(x[u]-x[s]))])
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['horizon','dense_feature','pairs','lewm_seen','dense_seen','lewm_unseen','dense_unseen','seen_improvement','seen_ci_low','seen_ci_high','unseen_improvement','unseen_ci_low','unseen_ci_high','gap_gain','gap_ci_low','gap_ci_high']);wr.writerows(rows)
    print(out.read_text())
if __name__=='__main__': main()
