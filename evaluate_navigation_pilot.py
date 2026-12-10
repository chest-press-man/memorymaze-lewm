import argparse,base64,csv,json,os,subprocess
from pathlib import Path
import numpy as np
import torch
from navigation_smoke import Simulator,Planner
from memorymaze_lewm.seen_probe import ball_window_pixels
from memorymaze_lewm.segments import red_pixels

class EvalSimulator(Simulator):
    def __enter__(self):
        prefix=Path.home()/'.conda/envs/memorymaze-render'
        env=os.environ.copy()
        for key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV'): env.pop(key,None)
        env.update(MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LD_LIBRARY_PATH=str(prefix/'lib'),LP_NUM_THREADS='2',OMP_NUM_THREADS='2')
        self.p=subprocess.Popen([str(prefix/'bin/python'),'-u','navigation_eval_worker.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
        return self
    def request(self,**req):
        self.p.stdin.write(json.dumps(req)+'\n');self.p.stdin.flush()
        line=self.p.stdout.readline()
        if not line: raise RuntimeError('Simulator exited')
        r=json.loads(line);r['rgb']=np.frombuffer(base64.b64decode(r['rgb']),np.uint8).reshape(64,64,3).copy()
        for k in ('agent_pos','targets_pos','targets_vec','maze_layout'): r[k]=np.asarray(r[k])
        return r

def distance(r):
    return float(np.linalg.norm(r['agent_pos']-r['targets_pos'][0]))

def visibility(r):
    v=r['targets_vec'][0]; x,y=abs(v[0]),v[1]
    if y>.1 and x<y+.3 and np.linalg.norm(v)<=3.5 and np.asarray(red_pixels(r['rgb'][None])).item()>=12 and ball_window_pixels(r['rgb'],v)>=40: return 1
    if y<-.3 or x>2*max(y,0)+.5: return 0
    return -1

def find_prefix(sim,seed,limit,delay,radius):
    r=sim.request(cmd='reset',seed=seed); records=[r]; actions=[]; vis=[visibility(r)]
    rng=np.random.default_rng(seed+100000)
    for _ in range(limit):
        a=int(rng.integers(1,6));r=sim.request(cmd='step',action=a);actions.append(a);records.append(r);vis.append(visibility(r))
        if r['last']: break
        if len(vis)>=20 and all(v==0 for v in vis[-delay:]) and 1 in vis[-20:-delay] and distance(r)>max(1.,radius):
            return actions,records[-20:],vis[-20:]
    return None

def replay(sim,seed,actions,reference):
    r=sim.request(cmd='reset',seed=seed); rec=[r]
    for a in actions:
        r=sim.request(cmd='step',action=a);rec.append(r)
        if r['last']: raise RuntimeError('Prefix terminated')
    rec=rec[-20:]
    for x,y in zip(rec,reference):
        if not np.array_equal(x['rgb'],y['rgb']) or not np.allclose(x['agent_pos'],y['agent_pos'],atol=1e-7,rtol=0) or not np.allclose(x['targets_pos'],y['targets_pos'],atol=1e-7,rtol=0): raise RuntimeError('Prefix replay mismatch')
    return rec

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--episodes',type=int,default=3);p.add_argument('--seed',type=int,default=10000);p.add_argument('--max-seeds',type=int,default=30);p.add_argument('--prefix-limit',type=int,default=300);p.add_argument('--delay',type=int,default=10);p.add_argument('--steps',type=int,default=200);p.add_argument('--candidates',type=int,default=64);p.add_argument('--horizon',type=int,choices=[10,20,30,40,50],default=10);p.add_argument('--radius',type=float,default=.5);a=p.parse_args()
    if not 1<=a.delay<20 or a.episodes<1 or a.steps<1 or a.candidates<2 or a.radius<=0 or a.prefix_limit+a.steps>=1000: raise ValueError('Invalid settings')
    torch.set_num_threads(1);out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    (out/'config.json').write_text(json.dumps(vars(a),indent=2));rows=[]; attempts=[]
    variants=[('random',None,None),('lewm_latent','lewm','latent'),('dense_latent','dense_memory','latent'),('dense_hidden','dense_memory','hidden'),('dense_hidden_reset3','dense_memory','hidden')]
    with EvalSimulator() as sim:
        selected=0
        for seed in range(a.seed,a.seed+a.max_seeds):
            result=find_prefix(sim,seed,a.prefix_limit,a.delay,a.radius);attempts.append({'seed':seed,'accepted':result is not None});(out/'attempts.json').write_text(json.dumps(attempts,indent=2))
            if result is None:
                print('SKIP seed',seed,flush=True);continue
            actions,reference,vis=result;selected+=1; print('PREFIX',seed,'steps',len(actions),'distance',distance(reference[-1]),'visibility',vis,flush=True)
            np.savez_compressed(out/f'prefix_{seed}.npz',actions=actions,rgb=np.asarray([r['rgb'] for r in reference]),visibility=vis,agent_pos=np.asarray([r['agent_pos'] for r in reference]),target_pos=reference[-1]['targets_pos'][0],maze_layout=reference[-1]['maze_layout'])
            for name,kind,feature in variants:
                rec=replay(sim,seed,actions,reference);r=rec[-1];init=distance(r);plan=None
                if kind:
                    plan=Planner(kind,feature);n=3 if name.endswith('reset3') else 20
                    plan.observe(rec[-n]['rgb'])
                    for j in range(1,n): plan.observe(rec[-n+j]['rgb'],actions[-(n-1)+j-1])
                rng=np.random.default_rng(seed+200000);dist=[init];pos=[r['agent_pos']];frames=[r['rgb']];chosen=[];costs=[];seen=[]
                for t in range(a.steps):
                    seq=rng.integers(0,6,size=(a.candidates,a.horizon))
                    if plan is None: action=int(seq[0,0]);cost=float('nan')
                    else:
                        before=None if plan.hidden is None else plan.hidden.clone();action,cost,_=plan.choose(seq)
                        if before is not None and not torch.equal(before,plan.hidden): raise RuntimeError('Planning modified actual state')
                    r=sim.request(cmd='step',action=action)
                    if plan is not None: plan.observe(r['rgb'],action)
                    dist.append(distance(r));pos.append(r['agent_pos']);frames.append(r['rgb']);chosen.append(action);costs.append(cost);seen.append(visibility(r))
                    if dist[-1]<=a.radius or r['last']: break
                success=dist[-1]<=a.radius
                row=dict(seed=seed,method=name,success=int(success),steps=len(chosen),steps_to_goal=len(chosen) if success else '',initial_distance=init,final_distance=dist[-1],min_distance=min(dist),path_length=float(np.linalg.norm(np.diff(np.asarray(pos),axis=0),axis=1).sum()),reacquired=int(1 in seen))
                rows.append(row);print(row,flush=True)
                np.savez_compressed(out/f'{seed}_{name}.npz',rgb=frames,actions=chosen,distance=dist,agent_pos=pos,predicted_terminal_distance=costs,visibility=seen,target_pos=reference[-1]['targets_pos'][0],maze_layout=reference[-1]['maze_layout'])
                with (out/'episodes.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
                del plan;torch.cuda.empty_cache()
            if selected==a.episodes: break
    if selected==0: raise RuntimeError('No eligible prefixes; inspect attempts.json')
    summary=[]
    for name,_,_ in variants:
        rr=[r for r in rows if r['method']==name]; ok=[r for r in rr if r['success']]
        summary.append(dict(method=name,n=len(rr),success_rate=sum(r['success'] for r in rr)/len(rr),mean_steps_success=float(np.mean([r['steps'] for r in ok])) if ok else None,mean_final_distance=float(np.mean([r['final_distance'] for r in rr])),mean_min_distance=float(np.mean([r['min_distance'] for r in rr])),reacquisition_rate=float(np.mean([r['reacquired'] for r in rr]))))
    (out/'summary.json').write_text(json.dumps({'requested':a.episodes,'completed':selected,'results':summary},indent=2));print(json.dumps(summary,indent=2),flush=True)
    print('NAVIGATION PILOT COMPLETE' if selected==a.episodes else 'NAVIGATION PILOT PARTIAL',flush=True)
if __name__=='__main__':main()
