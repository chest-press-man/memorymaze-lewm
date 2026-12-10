import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from evaluate_navigation_pilot import EvalSimulator,distance,visibility
from navigation_smoke import Planner
from math import comb


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    src=Path(a.source);out=Path(a.out)
    cfg=json.loads((src/'config.json').read_text());summary=json.loads((src/'summary.json').read_text())
    with (src/'episodes.csv').open() as f: old=[r for r in csv.DictReader(f) if r['method']=='dense_latent']
    assert len(old)==30==summary['completed'] and len({r['seed'] for r in old})==30
    assert cfg['delay']==10 and cfg['horizon']==10 and cfg['candidates']==64 and cfg['steps']==200 and cfg['radius']==.5
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False)
    (out/'config.json').write_text(json.dumps({'source':str(src),'settings':cfg,'method':'dense_latent_reset3','initial_frames':3},indent=2))
    rows=[]
    with EvalSimulator() as sim:
        for original in old:
            seed=int(original['seed'])
            with np.load(src/f'prefix_{seed}.npz',allow_pickle=False) as f: prefix={k:f[k] for k in f.files}
            actions=prefix['actions'];rec=[sim.request(cmd='reset',seed=seed)]
            for action in actions:
                rec.append(sim.request(cmd='step',action=int(action)))
                if rec[-1]['last']: raise RuntimeError('Prefix terminated')
            rec=rec[-20:];r=rec[-1]
            np.testing.assert_array_equal(np.asarray([x['rgb'] for x in rec]),prefix['rgb'])
            np.testing.assert_allclose(np.asarray([x['agent_pos'] for x in rec]),prefix['agent_pos'],atol=1e-7,rtol=0)
            np.testing.assert_allclose(r['targets_pos'][0],prefix['target_pos'],atol=1e-7,rtol=0)
            np.testing.assert_array_equal(r['maze_layout'],prefix['maze_layout'])
            vis=np.array([visibility(x) for x in rec]);np.testing.assert_array_equal(vis,prefix['visibility'])
            assert len(rec)==20 and np.all(vis[-10:]==0) and 1 in vis[:-10]
            init=distance(r);np.testing.assert_allclose(init,float(original['initial_distance']),atol=1e-7,rtol=0)
            plan=Planner('dense_memory','latent');plan.observe(rec[-3]['rgb'])
            for j in (1,2): plan.observe(rec[-3+j]['rgb'],int(actions[-3+j]))
            rng=np.random.default_rng(seed+200000);dist=[init];pos=[r['agent_pos']];frames=[r['rgb']];chosen=[];costs=[];seen=[]
            for t in range(cfg['steps']):
                seq=rng.integers(0,6,size=(cfg['candidates'],cfg['horizon']))
                before=plan.hidden.clone();action,cost,_=plan.choose(seq)
                if not torch.equal(before,plan.hidden): raise RuntimeError('Planning modified actual memory')
                r=sim.request(cmd='step',action=action);plan.observe(r['rgb'],action)
                dist.append(distance(r));pos.append(r['agent_pos']);frames.append(r['rgb']);chosen.append(action);costs.append(cost);seen.append(visibility(r))
                if dist[-1]<=cfg['radius'] or r['last']: break
            success=dist[-1]<=cfg['radius'];name='dense_latent_reset3'
            row=dict(seed=seed,method=name,success=int(success),steps=len(chosen),steps_to_goal=len(chosen) if success else '',initial_distance=init,final_distance=dist[-1],min_distance=min(dist),path_length=float(np.linalg.norm(np.diff(np.asarray(pos),axis=0),axis=1).sum()),reacquired=int(1 in seen))
            rows.append(row);print(row,flush=True)
            np.savez_compressed(out/f'{seed}_{name}.npz',rgb=frames,actions=chosen,distance=dist,agent_pos=pos,predicted_terminal_distance=costs,visibility=seen,target_pos=prefix['target_pos'],maze_layout=prefix['maze_layout'])
            with (out/'episodes.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
            del plan;torch.cuda.empty_cache()
    idx=np.random.default_rng(42).integers(0,len(rows),size=(50000,len(rows)))
    comparisons={}
    for key in ('success','final_distance','min_distance','reacquired','path_length','steps'):
        full=np.array([float(r[key]) for r in old]);reset=np.array([float(r[key]) for r in rows]);delta=full-reset if key in ('success','reacquired') else reset-full
        comparisons[key]={'full20':float(full.mean()),'reset3':float(reset.mean()),'improvement_full20':float(delta.mean()),'ci95':np.quantile(delta[idx].mean(1),[.025,.975]).tolist()}
        if key in ('success','reacquired'):
            b=int(((full==1)&(reset==0)).sum());c=int(((full==0)&(reset==1)).sum());n=b+c
            comparisons[key].update(full_only=b,reset_only=c,exact_mcnemar_p=min(1.,2*sum(comb(n,i) for i in range(min(b,c)+1))/2**n))
    result={'completed':len(rows),'bootstrap':50000,'comparison':comparisons};(out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True);print('LATENT RESET3 COMPLETE',flush=True)
if __name__=='__main__':main()
