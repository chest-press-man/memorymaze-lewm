import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from memorymaze_lewm.data import action_stats, cached_episode, make_window, normalize_action, preprocess, validate_splits
from memorymaze_lewm.io import read_json, sha256, write_json
from rlewm.model import build_model
from rlewm.model import initialize_rlewm
from memorymaze_lewm.vendor.sigreg import SIGReg
from rlewm.train import loss_values


def position_targets(d, start, num_frames, object_id=0):
    """Next-frame ego-relative targets matching embeddings[:, 1:].

    Assumes make_window returns consecutive image frames beginning at start.
    Uses only model_train/model_val episodes, never probe/test labels.
    """
    if 'targets_vec' not in d:
        raise KeyError('Episode has no targets_vec for spatial supervision')
    coords = np.asarray(d['targets_vec'])
    if coords.ndim != 3 or coords.shape[-1] != 2:
        raise ValueError(f'Unexpected targets_vec shape: {coords.shape}')
    if not (0 <= object_id < coords.shape[1]):
        raise ValueError(f'object_id {object_id} unavailable; shape={coords.shape}')
    positions = coords[start + 1:start + num_frames, object_id]
    if positions.shape != (num_frames - 1, 2) or not np.isfinite(positions).all():
        raise ValueError('Invalid or misaligned position target window')
    return positions.astype(np.float32, copy=False)


def make_batch(paths,rng,batch_size,stats,size,history=3,object_id=0):
    pixels=[];actions=[];positions=[]
    for _ in range(batch_size):
        p=paths[int(rng.integers(len(paths)))];d=cached_episode(p)
        for attempt in range(50):
            start=int(rng.integers(len(d['image'])-history))
            try:images,acts=make_window(d,start,history=history);break
            except ValueError:
                if attempt==49:raise
        if len(images) != len(acts) + 1:
            raise ValueError('Unexpected make_window frame/action alignment')
        pixels.append(preprocess(images,size));actions.append(normalize_action(acts,stats))
        positions.append(position_targets(d,start,len(images),object_id))
    return (torch.stack(pixels), torch.from_numpy(np.stack(actions)),
            torch.from_numpy(np.stack(positions)))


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


def indexed_validation(model,entries,batch_size,stats,size,device,regularizer,weight,history=3,spatial_weight=0.1,object_id=0):
    values=[];weights=[]
    with torch.inference_mode():
        for begin in range(0,len(entries),batch_size):
            batch=entries[begin:begin+batch_size];pixels=[];actions=[];positions=[]
            for entry in batch:
                d=cached_episode(entry['path'])
                images,acts=make_window(d,entry['start'],history=history)
                if len(images) != len(acts) + 1:
                    raise ValueError('Unexpected make_window frame/action alignment')
                pixels.append(preprocess(images,size));actions.append(normalize_action(acts,stats))
                positions.append(position_targets(d,entry['start'],len(images),object_id))
            vals=loss_values(
                model,torch.stack(pixels).to(device),torch.from_numpy(np.stack(actions)).to(device),
                regularizer,weight,target_positions=torch.from_numpy(np.stack(positions)).to(device),
                spatial_weight=spatial_weight)
            total,mse,reg,std=vals
            spatial=(total-mse-weight*reg)/spatial_weight
            values.append([float(mse),float(reg),float(std),float(spatial)])
            weights.append(len(batch))
    return np.average(values,axis=0,weights=weights).tolist()


def save_checkpoint(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)


def train(config_path,splits_path,run_dir,pretrained_dir=None,resume=False,model_factory=None,stop_after=None,init_checkpoint=None):
    if init_checkpoint and (resume or pretrained_dir):raise ValueError('init_checkpoint cannot be combined with pretrained or resume')
    cfg=read_json(config_path);split_record=read_json(splits_path);splits=split_record['splits'];validate_splits(splits)
    spatial_weight=float(cfg.get('spatial_weight',0.1))
    object_id=int(cfg.get('spatial_object_id',0))
    if spatial_weight<=0 or not math.isfinite(spatial_weight):
        raise ValueError('spatial_weight must be finite and positive')

    normalizer_paths=split_record.get('normalizer_train',splits['model_train'])
    if not set(normalizer_paths)<=set(splits['model_train']):raise ValueError('Action normalizer must use model-train episodes only')
    if cfg['history']<1 or cfg['frameskip']!=1 or cfg['batch_size']<2:raise ValueError('Expected history>=1/frameskip1/batch>=2')
    device=cfg['device']
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; choose CPU pilot explicitly')
    torch.set_num_threads(cfg['threads']);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(cfg['seed'])
    run=Path(run_dir)
    if run.exists() and any(run.iterdir()) and not resume:raise FileExistsError('New run needs an empty output directory; use --resume to continue')
    run.mkdir(parents=True,exist_ok=True);(run/'checkpoints').mkdir(exist_ok=True)
    signature={'split_hash':sha256(splits_path),'config':cfg}
    if model_factory:signature['model_factory']=model_factory
    rng=np.random.default_rng(cfg['seed']);step=0;best=math.inf
    last=run/'checkpoints/last.pt'
    if resume:
        checkpoint=torch.load(last,map_location='cpu',weights_only=False)
        if checkpoint['signature']!=signature:raise ValueError('Resume config/split mismatch')
        model_cfg=checkpoint['model_config'];model=build_model(model_cfg);model.load_state_dict(checkpoint['model'])
        stats=checkpoint['action_stats'];provenance=checkpoint['initialization'];step=checkpoint['update'];best=checkpoint['best_validation_mse']
    elif init_checkpoint:
        source=torch.load(init_checkpoint,map_location='cpu',weights_only=False)
        model_cfg=dict(source['model_config'])
        model=build_model(model_cfg)
        # Restore the pretrained R-LeWM (base + GRU + correction), while
        # initializing only the newly introduced position head.
        current = model.state_dict()
        saved = source['model']
        expected_new = {'position_head.weight', 'position_head.bias'}
        incompatible = [
            key for key, value in saved.items()
            if key in current and current[key].shape != value.shape
        ]
        if incompatible:
            raise ValueError(f'Checkpoint parameter shape mismatch: {incompatible}')
        unused = set(saved) - set(current)
        if unused:
            raise ValueError(f'Unexpected source checkpoint parameters: {sorted(unused)}')
        result = model.load_state_dict(saved, strict=False)
        missing = set(result.missing_keys)
        if not missing.issubset(expected_new):
            raise ValueError(f'Unexpected missing checkpoint parameters: {sorted(missing)}')
        if result.unexpected_keys:
            raise ValueError(f'Unexpected checkpoint parameters: {result.unexpected_keys}')
        transfer = {
            'loaded_into': 'rlewm',
            'transferred_keys': list(saved),
            'new_keys': sorted(missing),
        }

        provenance={'source_checkpoint':str(Path(init_checkpoint).resolve()),'sha256':sha256(init_checkpoint),**transfer}
        stats=source['action_stats']
    else:
        if model_factory is not None:
            raise ValueError("R-LeWM trainer does not accept model_factory")
        if pretrained_dir is None:
            raise ValueError("R-LeWM requires pretrained_dir")
        model,model_cfg,provenance=initialize_rlewm(pretrained_dir)
        stats=action_stats(normalizer_paths)
    if resume and step>=cfg['updates']:
        print('Configured training already complete; existing artifacts preserved.',flush=True)
        return run/'checkpoints/best.pt'
    target_update=min(cfg['updates'],stop_after) if stop_after is not None else cfg['updates']
    if target_update<=step:raise ValueError('stop_after must exceed restored update')
    # Freeze the pretrained LeWM only for baseline-checkpoint experiments.
    if init_checkpoint or (resume and checkpoint.get('initialization', {}).get('frozen_base')):
        for param in model.base.parameters():
            param.requires_grad_(False)

        provenance['frozen_base'] = True

    model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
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
    model.eval()
    cpu_state=torch.get_rng_state();cuda_state=torch.cuda.get_rng_state_all() if device=='cuda' else None
    if resume and 'initial_validation_std' in checkpoint:
        initial_std=checkpoint['initial_validation_std']
    else:
        initial_index=validation_index or fixed_validation_index(splits['model_val'],cfg['seed']+10000,history=cfg['history'])
        initial_values=indexed_validation(model,initial_index,cfg['batch_size'],stats,cfg['image_size'],device,regularizer,cfg['sigreg_weight'],history=cfg['history'],spatial_weight=spatial_weight,object_id=object_id)
        initial_std=initial_values[2]
        if not np.isfinite(initial_values).all() or initial_std<=0:raise FloatingPointError('Invalid initial validation representation')
        write_json(run/'initial_validation.json',{'mse':initial_values[0],'sigreg':initial_values[1],'latent_std':initial_std,'spatial_loss':initial_values[3],'eligible_std_floor':max(1e-3,.1*initial_std)})
    torch.set_rng_state(cpu_state)
    if cuda_state is not None:torch.cuda.set_rng_state_all(cuda_state)
    if validation_index is not None:write_json(run/'validation_index.json',validation_index)
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    def snapshot():
        return {'model':model.state_dict(),'model_config':model_cfg,'config':cfg,'action_stats':stats,
                'initialization':provenance,'initial_validation_std':initial_std,'optimizer':optimizer.state_dict(),'update':step,'best_validation_mse':best,
                'sampler_state':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),
                'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),
                'cuda_rng':torch.cuda.get_rng_state_all() if device=='cuda' else None,'signature':signature}
    with (run/'training.jsonl').open('a') as log:
        while step<target_update:
            begin=time.perf_counter();model.train()
            if provenance.get('frozen_base'):
                model.base.eval()
            pixels,actions,positions=make_batch(splits['model_train'],rng,cfg['batch_size'],stats,cfg['image_size'],history=cfg['history'],object_id=object_id)
            pixels=pixels.to(device);actions=actions.to(device);positions=positions.to(device)
            # Explicit deterministic warmup/cosine schedule, recoverable from update.
            warmup=min(100,max(1,cfg['updates']//10))
            scale=min(1.,(step+1)/warmup)*.5*(1+math.cos(math.pi*max(0,step-warmup)/max(1,cfg['updates']-warmup)))
            for group in optimizer.param_groups:group['lr']=cfg['learning_rate']*scale
            optimizer.zero_grad(set_to_none=True)
            total,mse,reg,std=loss_values(
                model,pixels,actions,regularizer,cfg['sigreg_weight'],
                target_positions=positions,spatial_weight=spatial_weight)
            spatial=(total-mse-cfg['sigreg_weight']*reg)/spatial_weight
            if not torch.isfinite(total):raise FloatingPointError('Nonfinite training loss')
            total.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Nonfinite gradient')
            if model.position_head.weight.grad is None or model.memory.weight_hh.grad is None:
                raise RuntimeError('Spatial head or GRU did not receive gradients')
            optimizer.step();step+=1
            row={'update':step,'loss':float(total.detach()),'prediction_mse':float(mse.detach()),'sigreg':float(reg.detach()),'spatial_loss':float(spatial.detach()),
                 'latent_std':float(std),'seconds':time.perf_counter()-begin,'lr':optimizer.param_groups[0]['lr']}
            if step%cfg['validate_every']==0 or step==target_update:
                model.eval();values=[]
                # Keep validation RNG consumption from changing subsequent training.
                cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else None
                with torch.inference_mode():
                    vrng=np.random.default_rng(cfg['seed']+10000)
                    for _ in range(0 if validation_index is not None else cfg['validation_batches']):
                        vp,va,vpos=make_batch(splits['model_val'],vrng,cfg['batch_size'],stats,cfg['image_size'],history=cfg['history'],object_id=object_id)
                        vals=loss_values(
                            model,vp.to(device),va.to(device),regularizer,cfg['sigreg_weight'],
                            target_positions=vpos.to(device),spatial_weight=spatial_weight)
                        vtotal,vmse,vreg,vstd=vals
                        vspatial=(vtotal-vmse-cfg['sigreg_weight']*vreg)/spatial_weight
                        values.append([float(vmse),float(vreg),float(vstd),float(vspatial)])
                if validation_index is not None:
                    values=indexed_validation(model,validation_index,cfg['batch_size'],stats,cfg['image_size'],device,regularizer,cfg['sigreg_weight'],history=cfg['history'],spatial_weight=spatial_weight,object_id=object_id)
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:torch.cuda.set_rng_state_all(cuda_rng)
                row['validation_mse'],row['validation_sigreg'],row['validation_latent_std'],row['validation_spatial_loss']=(values if validation_index is not None else np.mean(values,0).tolist())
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
             'purpose':cfg['purpose'],'claim':'fixed-budget execution; convergence and memory performance require separate evidence'}
    write_json(run/'training_summary.json',summary)
    print(json.dumps(summary),flush=True)
    if not (run/'checkpoints/best.pt').exists():raise RuntimeError('No checkpoint passed the preregistered variance and finite-value gate')
    return run/'checkpoints/best.pt'
