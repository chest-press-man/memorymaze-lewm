import argparse,base64,json,os,subprocess,sys
from pathlib import Path
import numpy as np
import torch
from memorymaze_lewm.data import preprocess,normalize_action
from memorymaze_lewm.model import load_adapter
from rlewm_belief_10step.adapter import build_adapter
from train_natural_compare_h0 import load,predict
from extract_natural_position import rollout_variable

class Simulator:
    def __enter__(self):
        prefix=Path.home()/'.conda/envs/memorymaze-render'
        env=os.environ.copy()
        for key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV'): env.pop(key,None)
        env.update(MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LD_LIBRARY_PATH=str(prefix/'lib'),LP_NUM_THREADS='2',OMP_NUM_THREADS='2')
        self.p=subprocess.Popen([str(prefix/'bin/python'),'-u','navigation_worker.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
        return self
    def request(self,**req):
        self.p.stdin.write(json.dumps(req)+'\n');self.p.stdin.flush()
        line=self.p.stdout.readline()
        if not line: raise RuntimeError('Simulator exited; see stderr')
        r=json.loads(line)
        return np.frombuffer(base64.b64decode(r['rgb']),np.uint8).reshape(64,64,3).copy(),r['last']
    def __exit__(self,*args):
        if self.p.poll() is None:
            try:
                self.p.stdin.write('{"cmd":"close"}\n');self.p.stdin.flush();self.p.wait(timeout=10)
            except (OSError,subprocess.TimeoutExpired): self.p.kill();self.p.wait()
        self.p.stdin.close();self.p.stdout.close()

class Planner:
    def __init__(self,kind,feature):
        self.kind=kind;self.feature=feature
        if kind=='lewm':
            self.a=load_adapter('artifacts/baseline500_v2/inference.pt','cuda')
        else:
            self.a=build_adapter(torch.load('runs/rlewm_dense_memory_10k_v1/checkpoints/update_10000.pt',map_location='cpu',weights_only=False),'cuda')
        self.model=self.a.model
        self.probe=load(Path('runs/natural_compare_v1')/kind/'probe_h0'/f'{feature}_probe.npz')
        self.reset()
    def reset(self): self.z=[];self.actions=[];self.hidden=None
    def action_emb(self,ids):
        raw=np.eye(6,dtype=np.float32)[np.asarray(ids,dtype=int)]
        return self.model.action_encoder(torch.from_numpy(normalize_action(raw,self.a.stats)).to(self.a.device))
    @torch.inference_mode()
    def observe(self,rgb,action=None):
        z=self.model.encode({'pixels':preprocess(rgb[None],self.a.config['image_size']).unsqueeze(0).to(self.a.device)})['emb'][:,0]
        if action is not None:
            assert self.z
            self.actions.append(int(action))
            if self.kind!='lewm': self.hidden=self.model.memory_step(self.z[-1],self.action_emb([[action]])[:,0],self.hidden)
        elif self.z: raise ValueError('Unexpected reset')
        if self.kind!='lewm' and self.hidden is None: self.hidden=self.model.initial_memory(1,z.device,z.dtype)
        self.z.append(z)
        self.z=self.z[-3:];self.actions=self.actions[-2:]
    @torch.inference_mode()
    def rollout(self,seq):
        b,h=seq.shape
        if self.kind=='lewm':
            assert len(self.z)==3
            past=np.broadcast_to(np.asarray(self.actions),(b,2))
            a=self.action_emb(np.concatenate([past,seq],axis=1))
            z=torch.stack(self.z,dim=1).expand(b,-1,-1).clone()
            for i in range(h):
                nxt=self.model.predict(z,a[:,i:i+3])[:,-1]
                z=torch.cat([z[:,1:],nxt[:,None]],dim=1)
            return nxt.float().cpu().numpy(),None
        a=self.action_emb(seq);z=self.z[-1].expand(b,-1).clone();hidden=self.hidden.expand(b,-1).clone()
        for i in range(h): z,hidden=self.model.predict_with_belief(z,a[:,i],hidden)
        return z.float().cpu().numpy(),hidden.float().cpu().numpy()
    def choose(self,seq):
        z,h=self.rollout(seq);x=z if self.feature=='latent' else h
        xy=predict(self.probe,x);cost=np.linalg.norm(xy,axis=-1)
        if not np.isfinite(cost).all(): raise FloatingPointError('Nonfinite cost')
        i=int(cost.argmin());return int(seq[i,0]),float(cost[i]),xy[i].tolist()
    def verify(self,images,actions,seq):
        z,h=self.rollout(seq[:2]);err=[]
        for i in range(2):
            past=np.eye(6,dtype=np.float32)[actions];future=np.eye(6,dtype=np.float32)[seq[i]]
            if self.kind=='lewm':
                ref=self.a.rollout(np.asarray(images[-3:]),past[-2:],future)[-1];err.append(float(np.max(np.abs(z[i]-ref))))
            else:
                full=np.concatenate([past,future,np.repeat(future[-1:],50-len(future),axis=0)])
                rz,rh=rollout_variable(self.a,np.asarray(images),full)
                err.extend([float(np.max(np.abs(z[i]-rz[len(future)]))),float(np.max(np.abs(h[i]-rh[len(future)])))])
        if max(err)>1e-3: raise RuntimeError(f'Rollout mismatch: {err}')
        print(self.kind,self.feature,'rollout replay max abs',max(err),flush=True)
        return max(err)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=10);p.add_argument('--candidates',type=int,default=64);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    torch.set_num_threads(1)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    if a.candidates<2 or a.steps<1: raise ValueError('Invalid options')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    rows=[];starts=[]
    with Simulator() as sim:
        for kind,feature in [('lewm','latent'),('dense_memory','latent'),('dense_memory','hidden')]:
            plan=Planner(kind,feature);rng=np.random.default_rng(a.seed)
            rgb,last=sim.request(cmd='reset',seed=a.seed);images=[rgb];actions=[];plan.observe(rgb)
            for action in [1,2]:
                rgb,last=sim.request(cmd='step',action=action);assert not last
                images.append(rgb);actions.append(action);plan.observe(rgb,action)
            if starts and not np.array_equal(starts[0],images): raise RuntimeError('Initial RGB differs between models')
            starts.append(np.asarray(images))
            seq=rng.integers(0,6,size=(a.candidates,10));replay=plan.verify(images,actions,seq)
            for t in range(a.steps):
                if t: seq=rng.integers(0,6,size=(a.candidates,10))
                before=None if plan.hidden is None else plan.hidden.clone()
                action,cost,xy=plan.choose(seq)
                if before is not None and not torch.equal(before,plan.hidden): raise RuntimeError('Planning changed real memory')
                rgb,last=sim.request(cmd='step',action=action);plan.observe(rgb,action)
                images.append(rgb);actions.append(action)
                row=dict(model=kind,feature=feature,step=t+1,action=action,predicted_distance=cost,predicted_xy=xy,last=last,replay_max_abs=replay)
                rows.append(row);print(row,flush=True)
                if last: break
            np.savez_compressed(out/f'{kind}_{feature}.npz',rgb=np.asarray(images),actions=np.asarray(actions))
            del plan;torch.cuda.empty_cache()
    (out/'trace.json').write_text(json.dumps(rows,indent=2));print('NAVIGATION SMOKE PASSED',flush=True)
if __name__=='__main__':main()
