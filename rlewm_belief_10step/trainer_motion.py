import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from memorymaze_lewm.data import action_stats, cached_episode, make_window, normalize_action, preprocess, validate_splits
from memorymaze_lewm.io import read_json, sha256, write_json
from rlewm_belief_10step.model import build_model
from memorymaze_lewm.vendor.sigreg import SIGReg
from rlewm_belief_10step.train_motion import loss_values, MotionHead


def make_batch(paths,rng,batch_size,stats,size,history=3):
    pixels=[];actions=[];poses=[];directions=[]
    for _ in range(batch_size):
        p=paths[int(rng.integers(len(paths)))];d=cached_episode(p)
        for attempt in range(50):
            start=int(rng.integers(len(d['image'])-history))
            try:images,acts=make_window(d,start,history=history);break
            except ValueError:
                if attempt==49:raise
        pixels.append(preprocess(images,size));actions.append(normalize_action(acts,stats))
        poses.append(d['agent_pos'][start:start+history+1].astype(np.float32))
        directions.append(d['agent_dir'][start:start+history+1].astype(np.float32))
    return (torch.stack(pixels),torch.from_numpy(np.stack(actions)),
            torch.from_numpy(np.stack(poses)),torch.from_numpy(np.stack(directions)))


def checkpoint_eligible(mse,latent_std,initial_std):
    return bool(np.isfinite([mse,latent_std,initial_std]).all() and initial_std>0 and latent_std>=max(1e-3,.1*initial_std))


def fixed_validation_index(paths,seed,history=3):
    rng=np.random.default_rng(seed);entries=[]
    for path in paths:
        d=cached_episode(path)
        for _ in range(1000):
            start=int(rng.integers(len(d['image'])-history))
            try:make_window(d,start,history=history);break
            except ValueError:continue
        else:raise ValueError('No valid validation window')
        entries.append({'path':path,'start':start})
    return entries


def indexed_validation(model,motion_head,entries,batch_size,stats,size,device,regularizer,weight,motion_weight,direction_weight,history=3,position_weight=1.0):
    values=[];weights=[]
    with torch.inference_mode():
        for begin in range(0,len(entries),batch_size):
            batch=entries[begin:begin+batch_size];pixels=[];actions=[];poses=[];directions=[]
            for entry in batch:
                d=cached_episode(entry['path']);start=entry['start']
                images,acts=make_window(d,start,history=history)
                pixels.append(preprocess(images,size));actions.append(normalize_action(acts,stats))
                poses.append(d['agent_pos'][start:start+history+1].astype(np.float32))
                directions.append(d['agent_dir'][start:start+history+1].astype(np.float32))
            vals=loss_values(model,motion_head,torch.stack(pixels).to(device),
                             torch.from_numpy(np.stack(actions)).to(device),
                             torch.from_numpy(np.stack(poses)).to(device),
                             torch.from_numpy(np.stack(directions)).to(device),
                             regularizer,weight,motion_weight,direction_weight,position_weight=position_weight)
            values.append([float(x) for x in vals[1:]]);weights.append(len(batch))
    return np.average(values,axis=0,weights=weights).tolist()


def save_checkpoint(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)


def train(config_path,splits_path,run_dir,pretrained_dir=None,resume=False,model_factory=None,stop_after=None,init_checkpoint=None):
    if init_checkpoint and (resume or pretrained_dir):raise ValueError('init_checkpoint cannot be combined with pretrained or resume')
    if not init_checkpoint and not resume:
        raise ValueError('Belief v1 requires --init-checkpoint of trained LeWM/R-LeWM; freeze pretrained base')
    cfg=read_json(config_path);split_record=read_json(splits_path);splits=split_record['splits'];validate_splits(splits)
    normalizer_paths=split_record.get('normalizer_train',splits['model_train'])
    if not set(normalizer_paths)<=set(splits['model_train']):raise ValueError('Action normalizer must use model-train episodes only')
    if cfg['history']<1 or cfg['frameskip']!=1 or cfg['batch_size']<2:raise ValueError('Expected history>=1/frameskip1/batch>=2')
    if cfg['history']!=12:raise ValueError('Multi-step v1 requires history=7 (3 observed + 5 predicted frames)')
    motion_weight=float(cfg.get('motion_weight', 0.1))
    direction_weight=float(cfg.get('motion_direction_weight', 1.0))
    position_weight=float(cfg.get('motion_position_weight', 1.0))
    if motion_weight<=0 or min(position_weight,direction_weight)<0 or (position_weight==0 and direction_weight==0):
        raise ValueError('Motion weight must be positive; position/direction weights nonnegative, with at least one active')
    device=cfg['device']
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; choose CPU pilot explicitly')
    torch.set_num_threads(cfg['threads']);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(cfg['seed'])
    run=Path(run_dir)
    if run.exists() and any(run.iterdir()) and not resume:raise FileExistsError('New run needs an empty output directory; use --resume to continue')
    run.mkdir(parents=True,exist_ok=True);(run/'checkpoints').mkdir(exist_ok=True)
    signature={'split_hash':sha256(splits_path),'config':cfg}
    if model_factory:
        raise ValueError('model_factory is not used by belief trainer')
    rng=np.random.default_rng(cfg['seed']);step=0;best=math.inf
    last=run/'checkpoints/last.pt'
    if resume:
        checkpoint=torch.load(last,map_location='cpu',weights_only=False)
        if checkpoint['signature']!=signature:raise ValueError('Resume config/split mismatch')
        model_cfg=checkpoint['model_config'];model=build_model(model_cfg);model.load_state_dict(checkpoint['model'])
        stats=checkpoint['action_stats'];provenance=checkpoint['initialization'];step=checkpoint['update'];best=checkpoint['best_validation_mse']
    elif init_checkpoint:
        source = torch.load(init_checkpoint, map_location='cpu', weights_only=False)
        model_cfg = dict(source['model_config'])
        model_cfg['_belief_hidden_dim'] = int(cfg.get('belief_hidden_dim', 1024))
        model_cfg['_belief_architecture'] = 'belief_only_v1'
        model = build_model(model_cfg)
        if any(k.startswith('belief_to_latent.') for k in source['model']):
            raise ValueError('Use a pretrained LeWM/R-LeWM checkpoint, not a Belief checkpoint; this experiment reinitializes the GRU/head')
        source_weights = source['model']
        # Accept pretrained LeWM or R-LeWM checkpoint. Copy ONLY the
        # pretrained base; belief GRU/head are new and must be trained.
        if any(k.startswith('base.') for k in source_weights):
            base_weights = {k[len('base.'):]: v for k, v in source_weights.items()
                            if k.startswith('base.')}
        else:
            base_weights = source_weights
        model.base.load_state_dict(base_weights, strict=True)
        provenance = {
            'source_checkpoint': str(Path(init_checkpoint).resolve()),
            'sha256': sha256(init_checkpoint),
            'loaded_into': 'base',
            'new_modules': ['memory', 'belief_to_latent'],
            'frozen_base': True,
            'architecture': 'belief_only_v1',
        }
        stats = source['action_stats']
    if resume and step>=cfg['updates']:
        print('Configured training already complete; existing artifacts preserved.',flush=True)
        return run/'checkpoints/best.pt'
    target_update=min(cfg['updates'],stop_after) if stop_after is not None else cfg['updates']
    if target_update<=step:raise ValueError('stop_after must exceed restored update')
    # Always freeze the transferred LeWM. Train only recurrent belief + readout.
    for param in model.base.parameters():
        param.requires_grad_(False)
    provenance['frozen_base'] = True

    model.to(device)
    # Create the training-only head after the main model; restore RNG so its
    # initialization does not perturb the original GRU/dropout RNG trajectory.
    torch_rng_head=torch.get_rng_state()
    cuda_rng_head=torch.cuda.get_rng_state_all() if device=='cuda' else None
    motion_head=MotionHead(hidden_dim=int(model_cfg.get('_belief_hidden_dim',1024))).to(device)
    torch.set_rng_state(torch_rng_head)
    if cuda_rng_head is not None:torch.cuda.set_rng_state_all(cuda_rng_head)
    if resume:motion_head.load_state_dict(checkpoint['motion_head'],strict=True)
    trainable_params = [p for p in model.parameters() if p.requires_grad] + list(motion_head.parameters())
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg['learning_rate'],
        weight_decay=cfg['weight_decay'],
    )

    print(
        'Trainable parameters:',
        sum(p.numel() for p in trainable_params),
        flush=True,
    )
    print(
        'Frozen base:',
        not any(p.requires_grad for p in model.base.parameters()),
        flush=True,
    )
    regularizer=SIGReg(num_proj=cfg['sigreg_projections']).to(device)
    print('Motion head trainable parameters:',sum(p.numel() for p in motion_head.parameters()),flush=True)
    if resume:
        optimizer.load_state_dict(checkpoint['optimizer']);rng.bit_generator.state=checkpoint['sampler_state']
        torch.set_rng_state(checkpoint['torch_rng']);np.random.set_state(checkpoint['numpy_rng']);random.setstate(checkpoint['python_rng'])
        if device=='cuda' and checkpoint.get('cuda_rng') is not None:torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
    before={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if v.is_floating_point() and not k.endswith(('running_mean','running_var'))}
    metadata={'config':cfg,'initialization':provenance,'action_stats':stats,'torch':torch.__version__,
              'device':device,'parameter_count':sum(p.numel() for p in model.parameters()),'signature':signature,
              'pretrained_weights_hash':sha256(Path(pretrained_dir)/'weights.pt') if pretrained_dir else None}
    if not resume:
        write_json(run/'config.json',metadata);write_json(run/'splits.json',read_json(splits_path))
    validation_index=fixed_validation_index(splits['model_val'],cfg['seed']+10000,history=cfg['history']) if cfg.get('validation_each_episode') else None
    model.eval();motion_head.eval()
    cpu_state=torch.get_rng_state();cuda_state=torch.cuda.get_rng_state_all() if device=='cuda' else None
    if resume and 'initial_validation_std' in checkpoint:
        initial_std=checkpoint['initial_validation_std']
    else:
        initial_index=validation_index or fixed_validation_index(splits['model_val'],cfg['seed']+10000,history=cfg['history'])
        initial_values=indexed_validation(model,motion_head,initial_index,cfg['batch_size'],stats,cfg['image_size'],device,regularizer,cfg['sigreg_weight'],motion_weight,direction_weight,history=cfg['history'],position_weight=position_weight)
        initial_std=initial_values[2]
        if not np.isfinite(initial_values).all() or initial_std<=0:raise FloatingPointError('Invalid initial validation representation')
        write_json(run/'initial_validation.json',{'mse':initial_values[0],'sigreg':initial_values[1],'latent_std':initial_std,'eligible_std_floor':max(1e-3,.1*initial_std)})
    torch.set_rng_state(cpu_state)
    if cuda_state is not None:torch.cuda.set_rng_state_all(cuda_state)
    if validation_index is not None:write_json(run/'validation_index.json',validation_index)
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    def snapshot():
        return {'model':model.state_dict(),'motion_head':motion_head.state_dict(),'model_config':model_cfg,'config':cfg,'action_stats':stats,
                'initialization':provenance,'initial_validation_std':initial_std,'optimizer':optimizer.state_dict(),'update':step,'best_validation_mse':best,
                'sampler_state':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),
                'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),
                'cuda_rng':torch.cuda.get_rng_state_all() if device=='cuda' else None,'signature':signature}
    with (run/'training.jsonl').open('a') as log:
        while step<target_update:
            begin=time.perf_counter();model.train();motion_head.train()
            if provenance.get('frozen_base'):
                model.base.eval()
            pixels,actions,poses,directions=make_batch(splits['model_train'],rng,cfg['batch_size'],stats,cfg['image_size'],history=cfg['history'])
            pixels=pixels.to(device);actions=actions.to(device);poses=poses.to(device);directions=directions.to(device)
            # Explicit deterministic warmup/cosine schedule, recoverable from update.
            warmup=min(100,max(1,cfg['updates']//10))
            scale=min(1.,(step+1)/warmup)*.5*(1+math.cos(math.pi*max(0,step-warmup)/max(1,cfg['updates']-warmup)))
            for group in optimizer.param_groups:group['lr']=cfg['learning_rate']*scale
            optimizer.zero_grad(set_to_none=True)
            total,mse,reg,std,motion,position,direction=loss_values(model,motion_head,pixels,actions,poses,directions,regularizer,cfg['sigreg_weight'],motion_weight,direction_weight,position_weight=position_weight)
            if not torch.isfinite(total):raise FloatingPointError('Nonfinite training loss')
            total.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in trainable_params):raise FloatingPointError('Nonfinite gradient')
            optimizer.step();step+=1
            row={'update':step,'loss':float(total.detach()),'prediction_mse':float(mse.detach()),'sigreg':float(reg.detach()),
                 'latent_std':float(std),'motion_loss':float(motion.detach()),'motion_pos_loss':float(position.detach()),
                 'motion_dir_loss':float(direction.detach()),'seconds':time.perf_counter()-begin,'lr':optimizer.param_groups[0]['lr']}
            if step%cfg['validate_every']==0 or step==target_update:
                model.eval();motion_head.eval();values=[]
                # Keep validation RNG consumption from changing subsequent training.
                cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else None
                with torch.inference_mode():
                    vrng=np.random.default_rng(cfg['seed']+10000)
                    for _ in range(0 if validation_index is not None else cfg['validation_batches']):
                        vp,va,vpos,vdir=make_batch(splits['model_val'],vrng,cfg['batch_size'],stats,cfg['image_size'],history=cfg['history'])
                        vals=loss_values(model,motion_head,vp.to(device),va.to(device),vpos.to(device),vdir.to(device),regularizer,cfg['sigreg_weight'],motion_weight,direction_weight,position_weight=position_weight)
                        values.append([float(x) for x in vals[1:]])
                if validation_index is not None:
                    values=indexed_validation(model,motion_head,validation_index,cfg['batch_size'],stats,cfg['image_size'],device,regularizer,cfg['sigreg_weight'],motion_weight,direction_weight,history=cfg['history'],position_weight=position_weight)
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:torch.cuda.set_rng_state_all(cuda_rng)
                (row['validation_mse'],row['validation_sigreg'],row['validation_latent_std'],
                 row['validation_motion_loss'],row['validation_motion_pos_loss'],row['validation_motion_dir_loss'])=(values if validation_index is not None else np.mean(values,0).tolist())
                if not np.isfinite(values).all():raise FloatingPointError('Nonfinite validation')
                is_best=row['validation_mse']<best and checkpoint_eligible(row['validation_mse'],row['validation_latent_std'],initial_std)
                if is_best:best=row['validation_mse']
                state=snapshot();save_checkpoint(last,state)
                if is_best:save_checkpoint(run/'checkpoints/best.pt',state)
            log.write(json.dumps(row)+'\n');log.flush();print(json.dumps(row),flush=True)
    delta={k:float((v.detach().cpu()-before[k]).abs().max()) for k,v in model.state_dict().items() if k in before}
    summary={'updates':step,'configured_updates':cfg['updates'],'completed':step==cfg['updates'],'elapsed_seconds':time.perf_counter()-started,'changed_parameter_tensors':sum(v>0 for v in delta.values()),
             'max_parameter_change':max(delta.values()),'encoder_changed_tensors':sum(v>0 for k,v in delta.items() if k.startswith('encoder.')),'predictor_changed_tensors':sum(v>0 for k,v in delta.items() if k.startswith('predictor.')),'best_validation_mse':best,'initial_validation_std':initial_std,'eligible_std_floor':max(1e-3,.1*initial_std),
             'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None,
             'motion_weight':motion_weight,'motion_direction_weight':direction_weight,'motion_position_weight':position_weight,
             'purpose':cfg.get('purpose','belief_multi5_motion'),'claim':'fixed-budget execution; convergence and memory performance require separate evidence'}
    write_json(run/'training_summary.json',summary)
    print(json.dumps(summary),flush=True)
    if not (run/'checkpoints/best.pt').exists():raise RuntimeError('No checkpoint passed the preregistered variance and finite-value gate')
    return run/'checkpoints/best.pt'
