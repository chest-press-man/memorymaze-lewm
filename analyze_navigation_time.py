import argparse,csv,json
from pathlib import Path
from math import comb
import numpy as np

HORIZONS=(10,20,30,50,100,200)
METRICS=('success','distance','min_distance','progress','path_length','reacquired','steps','motion_per_step','stationary_rate')

def read(root,method):
    with (root/'episodes.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['method']==method]
    assert len(rows)==30 and len({r['seed'] for r in rows})==30,(root,method,len(rows))
    result={}
    for r in rows:
        seed=int(r['seed']); n=int(r['steps'])
        with np.load(root/f'{seed}_{method}.npz',allow_pickle=False) as f:
            d=f['distance'].astype(float); pos=f['agent_pos'].astype(float); vis=f['visibility']; actions=f['actions']; target=f['target_pos']; layout=f['maze_layout']
        assert d.shape==(n+1,) and pos.shape==(n+1,2) and vis.shape==(n,) and actions.shape==(n,)
        assert np.isfinite(d).all() and np.isfinite(pos).all() and np.isin(vis,[-1,0,1]).all() and np.isin(actions,np.arange(6)).all()
        move=np.linalg.norm(np.diff(pos,axis=0),axis=1); path=np.r_[0,np.cumsum(move)]
        np.testing.assert_allclose(d,np.linalg.norm(pos-target,axis=1),atol=1e-6,rtol=1e-6)
        np.testing.assert_allclose([d[0],d[-1],d.min(),path[-1]],[float(r[k]) for k in ('initial_distance','final_distance','min_distance','path_length')],atol=1e-6,rtol=1e-6)
        assert int((d<=.5).any())==int(r['success']) and int((vis==1).any())==int(r['reacquired'])
        first=np.flatnonzero(vis==1); first=int(first[0]+1) if len(first) else None
        result[seed]=dict(d=d,pos=pos,vis=vis,actions=actions,move=move,path=path,first=first,target=target,layout=layout,n=n)
    return result

def at(x,h):
    n=min(h,x['n']); d=x['d'][:n+1]; path=x['path'][n]; first=x['first']
    return dict(success=float((d<=.5).any()),distance=float(d[-1]),min_distance=float(d.min()),progress=float(d[0]-d[-1]),path_length=float(path),reacquired=float(first is not None and first<=n),steps=n,motion_per_step=float(path/max(n,1)),stationary_rate=float(np.mean(x['move'][:n]<1e-3)) if n else 0.)

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('runs/navigation_test30_v1'));p.add_argument('--reset',type=Path,default=Path('runs/navigation_latent_reset3_v1'));p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    cfg=json.loads((a.source/'config.json').read_text());assert cfg['steps']==200 and cfg['radius']==.5
    data={m:read(a.source,m) for m in ('random','lewm_latent','dense_latent','dense_hidden','dense_hidden_reset3')};data['dense_latent_reset3']=read(a.reset,'dense_latent_reset3')
    seeds=sorted(data['dense_latent']);assert len(seeds)==30
    for m,records in data.items():
        assert sorted(records)==seeds
        for s,x in records.items():
            ref=data['dense_latent'][s]
            np.testing.assert_allclose(x['pos'][0],ref['pos'][0],atol=1e-7,rtol=0);np.testing.assert_allclose(x['target'],ref['target'],atol=1e-7,rtol=0);np.testing.assert_array_equal(x['layout'],ref['layout'])
    a.out.mkdir(parents=True,exist_ok=False)
    per=[];summary=[];comparisons=[];rng=np.random.default_rng(42);idx=rng.integers(0,30,(50000,30))
    for h in HORIZONS:
        vals={}
        for m,records in data.items():
            vals[m]=[at(records[s],h) for s in seeds]
            per.extend(dict(seed=s,method=m,horizon=h,**v) for s,v in zip(seeds,vals[m]))
            summary.append(dict(method=m,horizon=h,n=30,**{k:float(np.mean([v[k] for v in vals[m]])) for k in METRICS}))
        for other in ('dense_latent_reset3','lewm_latent','random'):
            for k in METRICS:
                full=np.array([v[k] for v in vals['dense_latent']]); base=np.array([v[k] for v in vals[other]])
                delta=full-base if k in ('success','progress','reacquired') else base-full
                lo,hi=np.quantile(delta[idx].mean(1),[.025,.975]);pv=''
                if k in ('success','reacquired'):
                    b=int(((full==1)&(base==0)).sum());c=int(((full==0)&(base==1)).sum());pv=min(1.,2*sum(comb(b+c,i) for i in range(min(b,c)+1))/2**(b+c))
                comparisons.append(dict(horizon=h,comparison='dense_latent_vs_'+other,metric=k,full=float(full.mean()),other=float(base.mean()),improvement=float(delta.mean()),ci_low=float(lo),ci_high=float(hi),mcnemar_p=pv))
    events=[];actionrows=[]
    for m,records in data.items():
        for s,x in records.items():
            t=x['first'];events.append(dict(seed=s,method=m,first_seen_step=t if t is not None else '',path_to_first_seen=float(x['path'][t]) if t is not None else '',distance_at_first_seen=float(x['d'][t]) if t is not None else '',observed_steps=x['n']))
        for h in HORIZONS:
            acts=np.concatenate([x['actions'][:h] for x in records.values()]);counts=np.bincount(acts.astype(int),minlength=6)
            actionrows.append(dict(method=m,horizon=h,total=len(acts),**{f'action_{i}_fraction':float(c/len(acts)) for i,c in enumerate(counts)}))
    eventpairs=[]
    for other in ('dense_latent_reset3','lewm_latent','random'):
        both=[s for s in seeds if data['dense_latent'][s]['first'] is not None and data[other][s]['first'] is not None]
        for k in ('first_seen_step','path_to_first_seen'):
            def value(x): return x['first'] if k=='first_seen_step' else x['path'][x['first']]
            full=np.array([value(data['dense_latent'][s]) for s in both]);base=np.array([value(data[other][s]) for s in both]);delta=base-full
            if both:
                ii=rng.integers(0,len(both),(50000,len(both)));lo,hi=np.quantile(delta[ii].mean(1),[.025,.975])
                eventpairs.append(dict(comparison=other,metric=k,n_both=len(both),full=float(full.mean()),other=float(base.mean()),improvement=float(delta.mean()),ci_low=float(lo),ci_high=float(hi)))
    for name,rows in [('per_seed',per),('time_summary',summary),('paired_comparison',comparisons),('first_reacquisition',events),('action_distribution',actionrows),('paired_first_reacquisition',eventpairs)]:
        if rows:write(a.out/(name+'.csv'),rows)
    for h in HORIZONS:
        print(f'\nH={h}: method success reacquired distance min_distance path_length')
        for r in summary:
            if r['horizon']==h and r['method'] in ('random','lewm_latent','dense_latent','dense_latent_reset3'):
                print(r['method'],*(f'{r[k]:.4f}' for k in ('success','reacquired','distance','min_distance','path_length')))
    print('\nFULL20 vs RESET3 (positive = Full20 advantage for task metrics)')
    for r in comparisons:
        if r['comparison']=='dense_latent_vs_dense_latent_reset3' and r['metric'] in ('success','distance','min_distance','reacquired','path_length'):
            print(r['horizon'],r['metric'],f"{r['improvement']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]")
    print('\nFIRST REACQUISITION, conditional on both methods reacquiring:',json.dumps(eventpairs,indent=2))
    print('COMPLETE',a.out)
if __name__=='__main__':main()
