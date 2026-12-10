import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from evaluate_navigation_pilot import EvalSimulator,distance,visibility
from navigation_smoke import Planner
from math import comb


@torch.inference_mode()
def rebuild_last3(plan):
    if len(plan.z)!=3 or len(plan.actions)!=2:
        raise RuntimeError("Expected three observed latents and two real actions")
    z=plan.z
    h=plan.model.initial_memory(1,z[0].device,z[0].dtype)
    for i,action in enumerate(plan.actions):
        h=plan.model.memory_step(z[i],plan.action_emb([[action]])[:,0],h)
    plan.hidden=h


def read_rows(path,method):
    with path.open() as f: rows=[r for r in csv.DictReader(f) if r["method"]==method]
    if len(rows)!=30 or len({r["seed"] for r in rows})!=30: raise ValueError("Expected 30 unique seeds: "+method)
    return {int(r["seed"]):r for r in rows}



def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);p.add_argument('--reset',default='runs/navigation_latent_reset3_v1');a=p.parse_args()
    src=Path(a.source);out=Path(a.out)
    cfg=json.loads((src/'config.json').read_text());summary=json.loads((src/'summary.json').read_text())
    with (src/'episodes.csv').open() as f: old=[r for r in csv.DictReader(f) if r['method']=='dense_latent']
    assert len(old)==30==summary['completed'] and len({r['seed'] for r in old})==30
    reset_rows=read_rows(Path(a.reset)/'episodes.csv','dense_latent_reset3')
    assert set(reset_rows)=={int(r['seed']) for r in old}
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    assert cfg['delay']==10 and cfg['horizon']==10 and cfg['candidates']==64 and cfg['steps']==200 and cfg['radius']==.5
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False)
    (out/'config.json').write_text(json.dumps({'source':str(src),'settings':cfg,'method':'dense_latent_continuous_reset3','initial_frames':3,'reset_every_real_step':True,'reset_reference':a.reset},indent=2))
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
                # Reconstruct from actual observations only; imagined rollout is unchanged.
                initial_hidden=plan.hidden.clone() if t==0 else None
                rebuild_last3(plan)
                if t==0: torch.testing.assert_close(plan.hidden,initial_hidden,atol=1e-6,rtol=1e-5)
                seq=rng.integers(0,6,size=(cfg['candidates'],cfg['horizon']))
                before=plan.hidden.clone();action,cost,_=plan.choose(seq)
                if not torch.equal(before,plan.hidden): raise RuntimeError('Planning modified actual memory')
                r=sim.request(cmd='step',action=action);plan.observe(r['rgb'],action)
                if t==0:
                    with np.load(Path(a.reset)/f'{seed}_dense_latent_reset3.npz',allow_pickle=False) as ref:
                        if action!=int(ref['actions'][0]): raise RuntimeError(f'First action differs from Reset3: {seed}')
                        np.testing.assert_array_equal(r['rgb'],ref['rgb'][1])
                        np.testing.assert_allclose(distance(r),ref['distance'][1],atol=1e-7,rtol=0)
                dist.append(distance(r));pos.append(r['agent_pos']);frames.append(r['rgb']);chosen.append(action);costs.append(cost);seen.append(visibility(r))
                if dist[-1]<=cfg['radius'] or r['last']: break
            success=dist[-1]<=cfg['radius'];name='dense_latent_continuous_reset3'
            row=dict(seed=seed,method=name,success=int(success),steps=len(chosen),steps_to_goal=len(chosen) if success else '',initial_distance=init,final_distance=dist[-1],min_distance=min(dist),path_length=float(np.linalg.norm(np.diff(np.asarray(pos),axis=0),axis=1).sum()),reacquired=int(1 in seen))
            rows.append(row);print(row,flush=True)
            np.savez_compressed(out/f'{seed}_{name}.npz',rgb=frames,actions=chosen,distance=dist,agent_pos=pos,predicted_terminal_distance=costs,visibility=seen,target_pos=prefix['target_pos'],maze_layout=prefix['maze_layout'])
            with (out/'episodes.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
            del plan;torch.cuda.empty_cache()
    idx=np.random.default_rng(42).integers(0,len(rows),size=(50000,len(rows)))
    comparisons={}
    for name,reference in [('full20',old),('reset3',[reset_rows[int(r['seed'])] for r in rows])]:
        metrics={}
        for key in ('success','final_distance','min_distance','reacquired','path_length','steps'):
            full=np.array([float(r[key]) for r in reference]);reset=np.array([float(r[key]) for r in rows]);delta=full-reset if key in ('success','reacquired') else reset-full
            metrics[key]={'reference':float(full.mean()),'continuous_reset3':float(reset.mean()),'improvement_reference':float(delta.mean()),'ci95':np.quantile(delta[idx].mean(1),[.025,.975]).tolist()}
            if key in ('success','reacquired'):
                b=int(((full==1)&(reset==0)).sum());c=int(((full==0)&(reset==1)).sum());n=b+c
                metrics[key].update(reference_only=b,continuous_only=c,exact_mcnemar_p=min(1.,2*sum(comb(n,i) for i in range(min(b,c)+1))/2**n))
        comparisons[name]=metrics
    result={'completed':len(rows),'bootstrap':50000,'comparison':comparisons};(out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True);print('CONTINUOUS RESET3 COMPLETE',flush=True)
if __name__=='__main__':main()
