"""Is the h20+ chance level a probe limitation or real information loss?  (seen-probe v2 follow-up)

Same latents, splits, class/episode weights, train-only standardization and val-BCE selection as the main probe.
Conditions (per arm):
  per_h_linear : a separate Linear probe for every horizon h1..h50
  per_h_mlp    : a separate MLP probe (D->64->1, ReLU) for every horizon h1..h50
  pooled_mlp   : one MLP probe over h1..h50 (main-probe setup, nonlinear)
  h0_linear / h0_mlp : positive control on the observed last-frame latent (positives = last frame visible)
Test is never used for selection. Pre-registered decision rule is in docs/SEEN_PROBE_STATUS.md (capacity check).
"""
import sys
from pathlib import Path

import numpy as np
import torch

from memorymaze_lewm import seen_probe as sp
from memorymaze_lewm.io import write_json

LINEAR_L2=[1e-4,1e-3,1e-2,1e-1,1.0];MLP_L2=[1e-4,1e-3,1e-2,1e-1];HIDDEN=64
CFG={'lr':1e-3,'max_epochs':2000,'eval_every':1,'seed':42,'dtype':'float64','mlp_hidden':HIDDEN,'linear_l2':LINEAR_L2,'mlp_l2':MLP_L2}


def subset(d,m):return {k:v[m] for k,v in d.items()}


def h0_rows(d):return subset(d,(d['horizon']==0)&((d['seen_label']==0)|d['last_initial_visible']))


def xyw(d):
    return d['latent'].astype(np.float64),d['seen_label'].astype(np.float64),sp.class_weights(d['seen_label'],d['source_episode_id'],d['eval_segment_id'])


def make(kind,D):
    if kind=='linear':return torch.nn.Linear(D,1).double()
    return torch.nn.Sequential(torch.nn.Linear(D,HIDDEN),torch.nn.ReLU(),torch.nn.Linear(HIDDEN,1)).double()


def fit(train,val,kind,cfg=CFG):
    """Weighted BCE + L2 on weights; best epoch per L2 by val BCE, best L2 by val BCE. Returns a scoring function."""
    x,y,w=xyw(train);vx,vy,vw=xyw(val)
    mean=(w[:,None]*x).sum(0);std=np.maximum(np.sqrt((w[:,None]*(x-mean)**2).sum(0)),1e-8)
    t=lambda a:torch.as_tensor(a,dtype=torch.float64)
    q,y,w=t((x-mean)/std),t(y),t(w);vq,vy,vw=t((vx-mean)/std),t(vy),t(vw)
    bce=torch.nn.functional.binary_cross_entropy_with_logits;best=None;search=[]
    for lam in cfg['linear_l2' if kind=='linear' else 'mlp_l2']:
        torch.manual_seed(cfg['seed']);net=make(kind,q.shape[1]);opt=torch.optim.Adam(net.parameters(),lr=cfg['lr']);local=None
        for epoch in range(1,cfg['max_epochs']+1):
            opt.zero_grad()
            l2=sum((p**2).sum() for n,p in net.named_parameters() if n.endswith('weight'))
            ((bce(net(q)[:,0],y,reduction='none')*w).sum()+lam*l2).backward();opt.step()
            if epoch%cfg['eval_every']==0:
                with torch.no_grad():vb=float((bce(net(vq)[:,0],vy,reduction='none')*vw).sum())
                if local is None or vb<local['val_bce']:local={'val_bce':vb,'epoch':epoch,'state':{k:v.clone() for k,v in net.state_dict().items()}}
        search.append({'l2':lam,'best_epoch':local['epoch'],'val_bce':local['val_bce']})
        if best is None or local['val_bce']<best['val_bce']:best=dict(local,l2=lam)
    net=make(kind,q.shape[1]);net.load_state_dict(best['state']);net.eval()
    def score(latent):
        with torch.no_grad():return torch.sigmoid(net(t((np.asarray(latent,np.float64)-mean)/std))[:,0]).numpy()
    return score,{'l2':best['l2'],'epoch':best['epoch'],'val_bce':best['val_bce'],'search':search}


def evaluate(d,score_by_h,n_boot):
    """score_by_h: {h: score_fn}; each horizon's rows scored by its own probe -> standard curve/summary/bootstrap."""
    s=np.full(len(d['horizon']),.5)
    for h,f in score_by_h.items():m=d['horizon']==h;s[m]=f(d['latent'][m])
    S,label,ep,_,_=sp.segment_table(d,s);c=sp.curve_metrics(S,label,ep)
    return {'summary':sp.summarize(c),'table':{h:{k:c[h][k] for k in ('balanced_accuracy','auroc')} for h in sp.TABLE_H},
            'curve_auroc':[c[h]['auroc'] for h in range(1,51)],'bootstrap':sp.bootstrap(S,label,ep,n=n_boot)}


def h0_control(train,val,test,kind,n_boot,cfg=CFG):
    f,info=fit(h0_rows(train),h0_rows(val),kind,cfg);out={'fit':info}
    for name,d in [('probe_val',h0_rows(val)),('test',h0_rows(test))]:
        S,label,ep,_,_=sp.segment_table(d,f(d['latent']));S=S[:,:1]
        out[name]=sp.curve_metrics(S,label,ep)[0]
        rng=np.random.default_rng(42);ids=np.unique(ep);a=[]
        for _ in range(n_boot):
            pick=rng.choice(ids,len(ids));idx=np.concatenate([np.flatnonzero(ep==e) for e in pick])
            newep=np.concatenate([[f'{e}#{k}']*int((ep==e).sum()) for k,e in enumerate(pick)]).astype(object)
            if label[idx].min()!=label[idx].max():a.append(sp.curve_metrics(S[idx],label[idx],newep)[0]['auroc'])
        out[name]['auroc_ci95']=[float(v) for v in np.quantile(a,[.025,.975])]
    return out


def run_arm(latents,out,n_boot=1000,horizons=range(1,51),cfg=CFG):
    train,val,test=(sp.load_rows(Path(latents)/f'{s}.npz') for s in sp.SPLITS);res={'config':cfg}
    for kind in ('linear','mlp'):
        fns={};fits={}
        for h in horizons:
            at=lambda d:subset(d,d['horizon']==h)
            fns[h],fits[h]=fit(at(train),at(val),kind,cfg)
        res[f'per_h_{kind}']={'fits':fits,'probe_val':evaluate(val,fns,n_boot),'test':evaluate(test,fns,n_boot)}
        print(kind,'per-h test',res[f'per_h_{kind}']['test']['table'],flush=True)
    pooled=lambda d:subset(d,d['horizon']>=1);f,info=fit(pooled(train),pooled(val),'mlp',cfg);fns={h:f for h in horizons}
    res['pooled_mlp']={'fit':info,'probe_val':evaluate(val,fns,n_boot),'test':evaluate(test,fns,n_boot)}
    print('pooled mlp test',res['pooled_mlp']['test']['table'],flush=True)
    for kind in ('linear','mlp'):res[f'h0_{kind}']=h0_control(train,val,test,kind,n_boot,cfg)
    write_json(Path(out)/'capacity.json',res);return res


if __name__=='__main__':
    torch.set_num_threads(int(__import__('os').environ.get('OMP_NUM_THREADS','3')))
    res=run_arm(sys.argv[1],sp.fresh_dir(sys.argv[2]))
    for k in ('per_h_linear','per_h_mlp','pooled_mlp'):
        b=res[k]['test']['bootstrap']['ci95'];s=res[k]['test']['summary']
        print(k,'h1-3',round(s['mean_h1_3']['auroc'],3),b['auroc_mean_h1_3'],'long',round(s['mean_h20_30_40_50']['auroc'],3),b['auroc_mean_long'])
    for k in ('h0_linear','h0_mlp'):print(k,'test auroc',round(res[k]['test']['auroc'],3),res[k]['test']['auroc_ci95'])
