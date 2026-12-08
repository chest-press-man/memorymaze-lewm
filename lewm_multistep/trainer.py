"""Fixed-budget experiment: pretrained LeWM Transformer + 5-step blind training.

Encoder/projector/action encoder frozen; predictor and pred_proj are trainable.
Uses same episode window sampler, train/model_val splits and optimizer schedule
as original LeWM trainer. Inference checkpoint advertises history=3, not 7.
"""
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from memorymaze_lewm.data import cached_episode, make_window, normalize_action, preprocess, validate_splits
from memorymaze_lewm.io import read_json, sha256, write_json
from memorymaze_lewm.model import create_model
from lewm_multistep.train import loss_values


def make_batch(paths, rng, batch_size, stats, image_size):
    pixels, actions = [], []
    for _ in range(batch_size):
        path = paths[int(rng.integers(len(paths)))]
        episode = cached_episode(path)
        if len(episode['image']) < 8:
            raise ValueError(f'Insufficient frames for 8-frame window in {path}')
        for trial in range(50):
            start = int(rng.integers(len(episode['image']) - 7))
            try:
                imgs, acts = make_window(episode, start, history=7)
                break
            except ValueError:
                if trial == 49:
                    raise
        pixels.append(preprocess(imgs, image_size))
        actions.append(normalize_action(acts, stats))
    return torch.stack(pixels), torch.from_numpy(np.stack(actions))


def fixed_validation_index(paths, seed):
    rng = np.random.default_rng(seed)
    entries = []
    for path in paths:
        episode = cached_episode(path)
        if len(episode['image']) < 8:
            raise ValueError(f'Insufficient frames in validation episode: {path}')
        for _ in range(1000):
            start = int(rng.integers(len(episode['image']) - 7))
            try:
                make_window(episode, start, history=7)
                break
            except ValueError:
                continue
        else:
            raise ValueError(f'No valid 8-frame window: {path}')
        entries.append({'path': path, 'start': start})
    return entries


def validate(model, entries, batch_size, stats, image_size, device):
    rows, counts = [], []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(entries), batch_size):
            batch = entries[start:start + batch_size]
            pix, act = [], []
            for record in batch:
                imgs, actions = make_window(cached_episode(record['path']), record['start'], history=7)
                pix.append(preprocess(imgs, image_size))
                act.append(normalize_action(actions, stats))
            loss, by_step, zstd = loss_values(
                model, torch.stack(pix).to(device),
                torch.from_numpy(np.stack(act)).to(device))
            rows.append([float(loss), float(zstd), *[float(x) for x in by_step]])
            counts.append(len(batch))
    vals = np.average(rows, axis=0, weights=counts)
    if not np.isfinite(vals).all():
        raise FloatingPointError('Nonfinite validation')
    return vals.tolist()


def checkpoint_eligible(mse, zstd, initial_std):
    return bool(np.isfinite([mse, zstd, initial_std]).all()
                and initial_std > 0 and zstd >= max(1e-3, .1 * initial_std))


def save_checkpoint(path, ckpt):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    torch.save(ckpt, temp)
    temp.replace(path)


def train(config_path, splits_path, run_dir, init_checkpoint, stop_after=None, resume=False):
    cfg = read_json(config_path)
    if cfg['history'] != 7 or cfg['frameskip'] != 1 or cfg['batch_size'] < 2:
        raise ValueError('Require history=7 (8 frames), frameskip=1, batch_size>=2')
    split_record = read_json(splits_path)
    splits = split_record['splits']
    validate_splits(splits)
    if not set(split_record.get('normalizer_train', splits['model_train'])) <= set(splits['model_train']):
        raise ValueError('Normalizer may use model_train only')
    device = cfg['device']
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('GPU CUDA unavailable')
    torch.set_num_threads(cfg['threads'])
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    random.seed(cfg['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg['seed'])
    run = Path(run_dir)
    if run.exists() and any(run.iterdir()) and not resume:
        raise FileExistsError(f'Nonempty run dir: {run}')
    run.mkdir(parents=True, exist_ok=True)
    (run/'checkpoints').mkdir(exist_ok=True)
    signature = {'config': cfg, 'split_hash': sha256(splits_path),
                 'init_hash': sha256(init_checkpoint), 'experiment': 'lewm_multi5_v1'}
    rng = np.random.default_rng(cfg['seed'])
    step, best = 0, math.inf
    if resume:
        source = torch.load(run/'checkpoints/last.pt', map_location='cpu', weights_only=False)
        if source['signature'] != signature:
            raise ValueError('Resume config/split/init mismatch')
        model_cfg = source['model_config']
        model = create_model(model_cfg)
        model.load_state_dict(source['model'], strict=True)
        stats = source['action_stats']
        provenance = source['initialization']
        step, best = source['update'], source['best_validation_mse']
        inference_cfg = source['config']
    else:
        source = torch.load(init_checkpoint, map_location='cpu', weights_only=False)
        model_cfg = copy.deepcopy(source['model_config'])
        for key in ('_belief_hidden_dim', '_belief_architecture', '_model_factory'):
            model_cfg.pop(key, None)
        model = create_model(model_cfg)
        src = source['model']
        if any(k.startswith('base.') for k in src):
            weights = {k[len('base.'):]: v for k,v in src.items() if k.startswith('base.')}
        else:
            weights = dict(src)
        # R-LeWM checkpoints can contain their own memory modules; strict base load only.
        model.load_state_dict(weights, strict=True)
        stats = source['action_stats']
        inference_cfg = copy.deepcopy(source['config'])
        inference_cfg['history'] = 3  # IMPORTANT: original LeWMAdapter requires history=3.
        provenance = {'source_checkpoint': str(Path(init_checkpoint).resolve()),
                      'source_hash': signature['init_hash'],
                      'initialization': 'warm-started pretrained Transformer',
                      'frozen': ['encoder','projector','action_encoder'],
                      'trainable': ['predictor','pred_proj']}
    if step >= cfg['updates']:
        print('Configured training already completed.', flush=True)
        return run/'checkpoints/best.pt'
    target_update = min(cfg['updates'], stop_after) if stop_after is not None else cfg['updates']
    if target_update <= step:
        raise ValueError('stop-after must exceed current update')
    # Prevent hidden training of encoder, projector or action encoder.
    allowed_prefixes = ('predictor.', 'pred_proj.')
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(allowed_prefixes))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not n_train:
        raise RuntimeError('No trainable Transformer predictor parameters')
    print('Trainable parameters:', n_train, flush=True)
    print('Trainable modules:', sorted({n.split('.')[0] for n,p in model.named_parameters() if p.requires_grad}), flush=True)
    model.to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    if resume:
        optimizer.load_state_dict(source['optimizer'])
        rng.bit_generator.state = source['sampler_state']
        torch.set_rng_state(source['torch_rng'])
        np.random.set_state(source['numpy_rng'])
        random.setstate(source['python_rng'])
        if device == 'cuda' and source.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(source['cuda_rng'])
    if not resume:
        write_json(run/'config.json', {'training_config': cfg, 'inference_config': inference_cfg,
                                       'initialization': provenance, 'action_stats': stats})
        write_json(run/'splits.json', split_record)
    val_index = fixed_validation_index(splits['model_val'], cfg['seed']+10000)
    write_json(run/'validation_index.json', val_index)
    model.eval()
    if resume:
        init_std = source['initial_validation_std']
    else:
        init_values = validate(model, val_index, cfg['batch_size'], stats, cfg['image_size'], device)
        init_std = init_values[1]
        write_json(run/'initial_validation.json', {'mse': init_values[0], 'latent_std': init_std,
                                                     'per_step_mse': init_values[2:]})
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()
    before = {n: p.detach().cpu().clone() for n,p in model.named_parameters()}

    def snapshot():
        # Compatible with memorymaze_lewm.model.load_adapter (factory omitted).
        return {'model': model.state_dict(), 'model_config': model_cfg,
                'config': inference_cfg, 'training_config': cfg,
                'action_stats': stats, 'initialization': provenance,
                'initial_validation_std': init_std, 'optimizer': optimizer.state_dict(),
                'update': step, 'best_validation_mse': best, 'signature': signature,
                'sampler_state': rng.bit_generator.state, 'torch_rng': torch.get_rng_state(),
                'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(),
                'cuda_rng': torch.cuda.get_rng_state_all() if device == 'cuda' else None}

    with (run/'training.jsonl').open('a') as logfile:
        while step < target_update:
            tic = time.perf_counter()
            model.eval()  # frozen projector BN stays in eval mode
            model.predictor.train()
            if hasattr(model, 'pred_proj'):
                model.pred_proj.train()
            pixels, actions = make_batch(splits['model_train'], rng, cfg['batch_size'],
                                         stats, cfg['image_size'])
            pixels, actions = pixels.to(device), actions.to(device)
            warmup = min(100, max(1, cfg['updates']//10))
            scale = min(1., (step+1)/warmup) * .5 * (
                1 + math.cos(math.pi*max(0,step-warmup)/max(1,cfg['updates']-warmup)))
            for group in optimizer.param_groups:
                group['lr'] = cfg['learning_rate'] * scale
            optimizer.zero_grad(set_to_none=True)
            loss, by_step, std = loss_values(model, pixels, actions)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError('Nonfinite parameter gradients')
            optimizer.step()
            step += 1
            row = {'update': step, 'loss': float(loss.detach()),
                   'prediction_mse': float(loss.detach()),
                   'per_step_mse': [float(x) for x in by_step],
                   'latent_std': float(std), 'lr': optimizer.param_groups[0]['lr'],
                   'seconds': time.perf_counter() - tic}
            if step % cfg['validate_every'] == 0 or step == target_update:
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state_all() if device=='cuda' else None
                vals = validate(model, val_index, cfg['batch_size'], stats, cfg['image_size'], device)
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state_all(cuda_rng)
                row['validation_mse'] = vals[0]
                row['validation_latent_std'] = vals[1]
                row['validation_per_step_mse'] = vals[2:]
                eligible = checkpoint_eligible(vals[0], vals[1], init_std)
                is_best = eligible and vals[0] < best
                if is_best:
                    best = vals[0]
                state = snapshot()
                save_checkpoint(run/'checkpoints/last.pt', state)
                if is_best:
                    save_checkpoint(run/'checkpoints/best.pt', state)
            logfile.write(json.dumps(row) + '\n')
            logfile.flush()
            print(json.dumps(row), flush=True)
    changes = {n: float((p.detach().cpu()-before[n]).abs().max()) for n,p in model.named_parameters()}
    summary = {'updates': step, 'configured_updates': cfg['updates'],
               'completed': step == cfg['updates'], 'best_validation_mse': best,
               'trainable_parameters': n_train,
               'changed_predictor_tensors': sum(v>0 for n,v in changes.items() if n.startswith(allowed_prefixes)),
               'changed_frozen_tensors': sum(v>0 for n,v in changes.items() if not n.startswith(allowed_prefixes)),
               'elapsed_seconds': time.perf_counter()-start_time,
               'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated() if device=='cuda' else None,
               'purpose': cfg.get('purpose', 'lewm_multistep_5')}
    write_json(run/'training_summary.json', summary)
    print(json.dumps(summary), flush=True)
    if not (run/'checkpoints/best.pt').is_file():
        raise RuntimeError('No eligible best checkpoint was saved')
    return run/'checkpoints/best.pt'
