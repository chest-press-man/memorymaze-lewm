"""Sanity checks of the seen-probe pipeline on the real v2 latents (plan + pass criteria: docs/SEEN_PROBE_STATUS.md).

A shuffled labels (leak check)   B planted long-horizon signal (sensitivity)   C metric cross-check   D train fit
Uses the unchanged main-probe trainer sp.fit_probe / PROBE_CONFIG. Test is only evaluated, never used for selection.
"""
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np

from memorymaze_lewm import seen_probe as sp
from memorymaze_lewm.io import write_json

PLANT_D=[0.25,0.5];PLANT_FROM=20


def shuffle_episode_labels(d,rng):
    """Swap pos/neg labels of a random half of episodes: class balance kept, link to latent broken."""
    d=dict(d);flip={e:rng.random()<.5 for e in np.unique(d['source_episode_id'])}
    m=np.array([flip[e] for e in d['source_episode_id']]);d['seen_label']=np.where(m,1-d['seen_label'],d['seen_label']);return d


def plant(d,u,shift):
    d=dict(d);m=(d['seen_label']==1)&(d['horizon']>=PLANT_FROM);lat=d['latent'].astype(np.float64).copy()
    lat[m]+=shift*u;d['latent']=lat;return d


def report(d,probe,n_boot):
    S,label,ep,_,_=sp.segment_table(d,sp.scores(probe,d['latent']));c=sp.curve_metrics(S,label,ep);s=sp.summarize(c)
    b=sp.bootstrap(S,label,ep,n=n_boot)['ci95']
    return {'auroc_h1_3':s['mean_h1_3']['auroc'],'ci_h1_3':b['auroc_mean_h1_3'],'auroc_long':s['mean_h20_30_40_50']['auroc'],
            'ci_long':b['auroc_mean_long'],'table':{h:c[h]['auroc'] for h in sp.TABLE_H},'lambda':probe['lambda'],'epoch':probe['epoch']}


def mann_whitney(sp_,sn):
    return float(((sp_[:,None]>sn[None,:]).sum()+.5*(sp_[:,None]==sn[None,:]).sum())/(len(sp_)*len(sn)))


def run(latents,main_probe,out,n_boot=1000,config=sp.PROBE_CONFIG,seed=42):
    train,val,test=(sp.load_rows(Path(latents)/f'{s}.npz') for s in sp.SPLITS);rng=np.random.default_rng(seed);res={}
    # A: shuffled labels
    p=sp.fit_probe(shuffle_episode_labels(train,rng),shuffle_episode_labels(val,rng),config)
    res['A_shuffled']=report(test,p,n_boot);ci=res['A_shuffled']['ci_h1_3'];res['A_shuffled']['pass']=bool(ci[0]<=.5<=ci[1])
    print('A',res['A_shuffled'],flush=True)
    # B: planted signal along a random direction, strength in units of the projection's std (train, h>=PLANT_FROM)
    u=rng.normal(size=train['latent'].shape[1]);u/=np.linalg.norm(u)
    sd=float(np.std(train['latent'][train['horizon']>=PLANT_FROM].astype(np.float64)@u))
    for dp in PLANT_D:
        tr,va,te=(plant(x,u,dp*sd) for x in (train,val,test));p=sp.fit_probe(tr,va,config);r=report(te,p,n_boot)
        r['expected_auroc']=.5*(1+erf(dp/sqrt(2)/sqrt(2)));r['pass']=bool(r['ci_long'][0]>.55) if dp==.5 else None
        res[f'B_planted_d{dp}']=r;print('B',dp,r,flush=True)
    # C + D: main probe, our weighted AUROC vs plain Mann-Whitney; train fit per horizon
    probe=sp.load_probe(main_probe);S,label,ep,_,_=sp.segment_table(test,sp.scores(probe,test['latent']));c=sp.curve_metrics(S,label,ep)
    diff=[abs(c[h]['auroc']-mann_whitney(S[label==1,h],S[label==0,h])) for h in range(1,51)]
    res['C_metric']={'max_abs_diff':float(max(diff)),'pass':bool(max(diff)<.02)};print('C',res['C_metric'],flush=True)
    S,label,ep,_,_=sp.segment_table(train,sp.scores(probe,train['latent']));c=sp.curve_metrics(S,label,ep)
    res['D_train_fit']={h:c[h]['auroc'] for h in sp.TABLE_H};print('D',res['D_train_fit'],flush=True)
    write_json(Path(out)/'sanity.json',res);return res


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],sp.fresh_dir(sys.argv[3]))
