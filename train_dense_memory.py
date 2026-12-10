import argparse, copy, json, random, time, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from memorymaze_lewm.io import read_json, sha256
from memorymaze_lewm.data import validate_splits
from memorymaze_lewm.vendor.sigreg import SIGReg
from rlewm_belief_10step.model import build_model
from rlewm_belief_10step.train_motion import recurrent_predictions, MotionHead
from rlewm_belief_10step.trainer_motion import make_batch, fixed_validation_index, save_checkpoint
from memorymaze_lewm.data import cached_episode, make_window, normalize_action, preprocess

OURS='runs/rlewm_belief_motion_10step/checkpoints/best.pt'
DENSE='artifacts/team_vjepa/dense_b/inference.pt'
SPLITS='runs/rlewm_belief_motion_10step/splits.json'

class MemoryHead(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.net=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,256),nn.GELU(),nn.Linear(256,194))
    def forward(self,h): return self.net(h)

@torch.no_grad()
def memory_target(base,pixels):
    # Last observed frame only. RGB-derived target; never fed to recurrent model.
    im=pixels[:,2].float(); mean=im.new_tensor([.485,.456,.406])[None,:,None,None]; std=im.new_tensor([.229,.224,.225])[None,:,None,None]
    rgb=(im*std+mean).clamp(0,1); r,g,b=rgb.unbind(1)
    mask=((r>.45)&(r>g*1.45)&(r>b*1.45)&(r-g>.18)&(r-b>.18)).float()
    weights=F.avg_pool2d(mask[:,None],14,14).flatten(1)
    visible=mask.sum((1,2))>=30*(im.shape[-1]/64)**2
    tok=base.teacher(im,interpolate_pos_encoding=True).last_hidden_state[:,1:].float()
    if tok.shape[1]!=weights.shape[1]: raise ValueError('Patch grid mismatch')
    w=weights/weights.sum(1,keepdim=True).clamp_min(1e-8)
    feat=(F.layer_norm(tok,(tok.shape[-1],))*w[:,:,None]).sum(1)
    axis=torch.linspace(-1+1/16,1-1/16,16,device=im.device); yy,xx=torch.meshgrid(axis,axis,indexing='ij')
    xy=w@torch.stack((xx.flatten(),yy.flatten()),dim=1)
    return feat,xy,visible

def losses(model,motion_head,memory_head,batch,reg,cfg,step,training):
    pixels,actions,poses,directions=batch
    output=model.encode({'pixels':pixels,'action':actions})
    emb=output['emb']; pred,h=recurrent_predictions(model,emb,output['act_emb'])
    mse=(pred.float()-emb[:,3:].float().detach()).square().mean()
    with torch.autocast(device_type=pixels.device.type,enabled=False):
        sig=reg(emb.transpose(0,1).float())
    dp=poses[:,3:]-poses[:,2:3]; d0=directions[:,2:3]; dk=directions[:,3:]
    target=torch.cat((dp,d0[...,0:1]*dk[...,1:2]-d0[...,1:2]*dk[...,0:1],(d0*dk).sum(-1,keepdim=True)),dim=-1)
    mo=motion_head(h).float(); pos=(mo[...,:2]-target[...,:2]).square().mean(); direction=(mo[...,2:]-target[...,2:]).square().mean()
    motion=pos+cfg.get('motion_direction_weight',1.)*direction
    feat,xy,visible=memory_target(model.base,pixels)
    mem=memory_head(h).float()
    pf=(mem[...,:192]-feat[:,None]).square().mean((1,2)); px=(mem[...,192:]-xy[:,None]).square().mean((1,2))
    valid=visible.float(); den=valid.sum().clamp_min(1)
    pf=(pf*valid).sum()/den; px=(px*valid).sum()/den
    memory=pf+px
    dense=pixels.new_zeros(())
    if training: dense,_=model.base.auxiliary_loss(pixels,step)
    total=mse+cfg['sigreg_weight']*sig+cfg['motion_weight']*motion+dense+cfg['memory_weight']*memory
    vals=dict(loss=total,mse=mse,sigreg=sig,motion=motion,dense=dense,memory=memory,patch_feature=pf,patch_xy=px,visible=valid.sum(),latent_std=emb.detach().float().std(dim=(0,1)).mean())
    return total,vals

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); p.add_argument('--updates',type=int,default=1000); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--memory-weight',type=float,default=.1); p.add_argument('--save-every',type=int,default=250); p.add_argument('--device',default='cuda',choices=['cuda','cpu']); p.add_argument('--fp32',action='store_true'); p.add_argument('--check-only',action='store_true'); a=p.parse_args()
    if a.updates<1 or a.batch_size<2 or a.save_every<1 or a.memory_weight<0: raise ValueError('Invalid arguments')
    torch.set_num_threads(3); torch.manual_seed(42); random.seed(42); np.random.seed(42); rng=np.random.default_rng(42)
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    out=Path(a.out)
    if not a.check_only and out.exists() and any(out.iterdir()): raise FileExistsError(out)
    old=torch.load(OURS,map_location='cpu',weights_only=False); dense=torch.load(DENSE,map_location='cpu',weights_only=False)
    cfg=copy.deepcopy(old['config']); cfg.update(updates=a.updates,batch_size=a.batch_size,device=a.device,memory_weight=a.memory_weight,encoder_lr=1e-5,head_lr=5e-5,seed=42,purpose='dense_patch_memory')
    split_record=read_json(SPLITS); splits=split_record['splits']; validate_splits(splits)
    model_cfg=copy.deepcopy(old['model_config']); model_cfg.update(_model_factory='rlewm_dense_memory.model:build_base',spatial_dense={'dense':True,'pooling':False})
    model=build_model(model_cfg)
    # Check every original parameter transfers; additional modules alone are new.
    res=model.load_state_dict(old['model'],strict=False)
    allowed=('base.teacher.','base.patch_predictor.','base.patch_norm.','base.patch_output.','base.patch_fusion.')
    if res.unexpected_keys or any(not(k.startswith(allowed) or k in ('base.mask_token','base.aux_rng_state')) for k in res.missing_keys): raise RuntimeError(str(res))
    # Verify dense checkpoint strictly using its own architecture before transplant.
    from memorymaze_lewm.model import create_model
    dm=create_model(dense['model_config']); dm.load_state_dict(dense['model'],strict=True)
    model.base.encoder.load_state_dict(dm.encoder.state_dict(),strict=True); model.base.projector.load_state_dict(dm.projector.state_dict(),strict=True); del dm,dense
    model.base.sync_teacher_from_student()
    # Keep original action encoder and unused Transformer frozen; adapt visual path + GRU.
    for mod in (model.base.action_encoder,model.base.predictor,model.base.pred_proj): mod.requires_grad_(False)
    motion=MotionHead(model.hidden_dim); motion.load_state_dict(old['motion_head'],strict=True); memory=MemoryHead(model.hidden_dim)
    stats=old['action_stats']; del old
    model.to(a.device); motion.to(a.device); memory.to(a.device); reg=SIGReg(num_proj=cfg['sigreg_projections']).to(a.device)
    enc=list(model.base.encoder.parameters())+list(model.base.projector.parameters())
    enc_ids={id(x) for x in enc}; other=[x for x in model.parameters() if x.requires_grad and id(x) not in enc_ids]+list(motion.parameters())+list(memory.parameters())
    optimizer=torch.optim.AdamW([{'params':enc,'lr':cfg['encoder_lr']},{'params':other,'lr':cfg['head_lr']}],weight_decay=cfg['weight_decay'])
    amp=a.device=='cuda' and not a.fp32 and torch.cuda.is_bf16_supported()
    print('Trainable:',sum(x.numel() for x in enc+other),'bf16:',amp,flush=True)
    provenance={'ours_hash':sha256(OURS),'dense_hash':sha256(DENSE),'split_hash':sha256(SPLITS),'config':cfg,'amp_bf16':amp,'red_target':'RGB heuristic on last observed frame; 30 equivalent pixels; no object GT; 4x4 regional fusion','checkpoint_selection':'fixed update snapshots, not test-selected'}
    if not a.check_only:
        (out/'checkpoints').mkdir(parents=True,exist_ok=True); (out/'provenance.json').write_text(json.dumps(provenance,indent=2)); (out/'splits.json').write_text(json.dumps(split_record,indent=2))
    val_index=fixed_validation_index(splits['model_val'],10042,history=12) if not a.check_only else []
    def validation():
        model.eval(); motion.eval(); memory.eval(); sums={}; count=0; visible_count=0
        cpu_rng=torch.get_rng_state(); gpu_rng=torch.cuda.get_rng_state_all() if a.device=='cuda' else None
        with torch.no_grad():
            for i in range(0,len(val_index),a.batch_size):
                rows=val_index[i:i+a.batch_size]; pix=[]; ac=[]; pos=[]; dirs=[]
                for row in rows:
                    d=cached_episode(row['path']); s=row['start']; im,act=make_window(d,s,history=12)
                    pix.append(preprocess(im,224)); ac.append(normalize_action(act,stats)); pos.append(d['agent_pos'][s:s+13].astype(np.float32)); dirs.append(d['agent_dir'][s:s+13].astype(np.float32))
                batch=[torch.stack(pix),*[torch.from_numpy(np.stack(x)) for x in (ac,pos,dirs)]]
                _,v=losses(model,motion,memory,[x.to(a.device) for x in batch],reg,cfg,0,False)
                n=len(rows); kvis=float(v['visible']); count+=n; visible_count+=kvis
                for k in ('mse','motion','latent_std','memory','patch_feature','patch_xy'):
                    sums[k]=sums.get(k,0)+float(v[k])*(kvis if k in ('memory','patch_feature','patch_xy') else n)
        torch.set_rng_state(cpu_rng)
        if gpu_rng is not None: torch.cuda.set_rng_state_all(gpu_rng)
        return {**{'val_'+k:v/max(1,visible_count if k in ('memory','patch_feature','patch_xy') else count) for k,v in sums.items()},'val_visible':visible_count}
    def save(step):
        base_state,export_cfg=model.base.inference_state(model_cfg)
        state={k:v for k,v in model.state_dict().items() if not k.startswith('base.')}; state.update({'base.'+k:v for k,v in base_state.items()})
        payload=dict(model=state,model_config=export_cfg,config=cfg,action_stats=stats,motion_head=motion.state_dict(),memory_head=memory.state_dict(),update=step,initialization=provenance)
        save_checkpoint(out/'checkpoints'/f'update_{step:04d}.pt',payload)
    total_visible=0; started=time.perf_counter()
    for step in range(1,(5 if a.check_only else a.updates)+1):
        model.train(); motion.train(); memory.train(); model.base.projector.eval(); model.base.action_encoder.eval()
        batch=[x.to(a.device) for x in make_batch(splits['model_train'],rng,a.batch_size,stats,224,history=12)]
        scale=min(1.,step/ min(50,a.updates))* (.5+.5*math.cos(math.pi*(step-1)/max(1,a.updates)))
        for group,lr in zip(optimizer.param_groups,(cfg['encoder_lr'],cfg['head_lr'])): group['lr']=lr*scale
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=a.device,dtype=torch.bfloat16,enabled=amp): total,vals=losses(model,motion,memory,batch,reg,cfg,step-1,True)
        if not torch.isfinite(total): raise FloatingPointError('Nonfinite loss')
        total.backward(); norm=torch.nn.utils.clip_grad_norm_(enc+other,5.,error_if_nonfinite=True)
        if step==1:
            for name,mod in [('encoder',model.base.encoder),('patch_fusion',model.base.patch_fusion),('gru',model.memory),('dense_predictor',model.base.patch_predictor)]:
                g=sum(float(p.grad.detach().abs().sum()) for p in mod.parameters() if p.grad is not None)
                if not g>0: raise RuntimeError('Missing gradient '+name)
                print('gradient',name,g,flush=True)
        optimizer.step(); model.base.after_optimizer_step(); total_visible+=float(vals['visible'])
        row={k:float(v.detach()) for k,v in vals.items()}; row.update(update=step,grad_norm=float(norm),visible_total=total_visible,elapsed=time.perf_counter()-started,peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30 if a.device=='cuda' else None)
        if not a.check_only and (step%a.save_every==0 or step==a.updates):
            save(step); row.update(validation())
        print(json.dumps(row),flush=True)
        if not a.check_only:
            with (out/'training.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
    if a.check_only:
        # Verify that training-only modules are removed and existing adapter can load export strictly.
        state,ec=model.base.inference_state(model_cfg); rebuilt=build_model(ec)
        full={k:v for k,v in model.state_dict().items() if not k.startswith('base.')}; full.update({'base.'+k:v for k,v in state.items()}); rebuilt.load_state_dict(full,strict=True)
        print('CHECK PASSED; visible samples:',total_visible,flush=True)
    elif a.memory_weight>0 and total_visible==0: raise RuntimeError('No visible patch targets during training')

if __name__=='__main__': main()
