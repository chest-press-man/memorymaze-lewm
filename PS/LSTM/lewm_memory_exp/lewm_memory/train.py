"""Training for stages 1, 2, 3a (cached latents, encoder frozen) and 3b (pixels, encoder unfrozen)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .adapter import pack_checkpoint, unpack_checkpoint
from .cache import verified_preprocess
from .common import load_baseline, log, progress, read_json, seed_all, write_json
from .memory import HISTORY, MemoryWorldModel, build_memory


# ----------------------------------------------------------------------------- data
class LatentData:
    """All cached latents of a split on the device; windows never cross a reset/terminal (repo rule)."""

    def __init__(self, cache_root, split, names, seq_len, stats, device, patch_cache=None):
        from memorymaze_lewm.data import normalize_action
        zs, acts, starts, offset = [], [], [], 0
        features = []
        for name in names:
            with np.load(Path(cache_root) / split / f'{name}.npz') as f:
                z, action, reset, terminal = f['z'], f['action'], f['reset'], f['terminal']
            n = len(z)
            if n >= seq_len:
                r = np.concatenate([[0], np.cumsum(reset)])
                t = np.concatenate([[0], np.cumsum(terminal)])
                s = np.arange(0, n - seq_len + 1)
                bad = (r[s + seq_len] - r[s + 1] > 0) | (t[s + seq_len - 1] - t[s] > 0)
                starts.append(s[~bad] + offset)
            zs.append(z)
            acts.append(normalize_action(action, stats))
            if patch_cache is not None:
                patch = np.load(patch_cache / split / f'{name}.npy', allow_pickle=False)
                if patch.shape != z.shape:
                    raise ValueError(f'Patch cache shape does not match CLS cache for {name}.')
                features.append(patch)
            offset += n
        self.seq_len = seq_len
        self.z = torch.from_numpy(np.concatenate(zs)).to(device)
        self.a = torch.from_numpy(np.concatenate(acts)).to(device)
        self.features = torch.from_numpy(np.concatenate(features)).to(device) if features else None
        self.starts = torch.from_numpy(np.concatenate(starts) if starts else np.zeros(0, np.int64)).to(device)
        if len(self.starts) == 0:
            raise SystemExit(f'{split}: 길이 {seq_len} 인 유효 window 가 없습니다. horizon 을 줄이세요.')
        self.offsets = torch.arange(seq_len, device=device)

    def batch(self, index):
        grid = self.starts[index.to(self.starts.device)][:, None] + self.offsets
        initial_features = self.features[grid[:, :HISTORY]] if self.features is not None else None
        return self.z[grid], self.a[grid[:, 1:]], initial_features

    def sample(self, batch, generator):
        return self.batch(torch.randint(len(self.starts), (batch,), generator=generator))

    def fixed(self, batches, batch, seed):
        generator = torch.Generator().manual_seed(seed)
        return [torch.randint(len(self.starts), (batch,), generator=generator) for _ in range(batches)]


class PixelData:
    """Raw uint8 frames of a subset of episodes in RAM (stage 3b)."""

    def __init__(self, paths, seq_len, stats):
        from memorymaze_lewm.data import load_episode, normalize_action
        self.images, self.actions, self.index = [], [], []
        for e, path in enumerate(paths):
            d = load_episode(path)
            n = len(d['image'])
            self.images.append(d['image'])
            self.actions.append(normalize_action(d['action'].astype(np.float32), stats))
            if n >= seq_len:
                r = np.concatenate([[0], np.cumsum(d['reset'])])
                t = np.concatenate([[0], np.cumsum(d['terminal'])])
                s = np.arange(0, n - seq_len + 1)
                bad = (r[s + seq_len] - r[s + 1] > 0) | (t[s + seq_len - 1] - t[s] > 0)
                self.index += [(e, int(x)) for x in s[~bad]]
        if not self.index:
            raise SystemExit(f'길이 {seq_len} 인 유효 window 가 없습니다.')
        self.seq_len = seq_len

    def batch(self, picks):
        images = np.stack([self.images[e][s:s + self.seq_len] for e, s in (self.index[i] for i in picks)])
        actions = np.stack([self.actions[e][s + 1:s + self.seq_len] for e, s in (self.index[i] for i in picks)])
        return torch.from_numpy(images), torch.from_numpy(actions)

    def sample(self, batch, rng):
        return self.batch(rng.integers(len(self.index), size=batch))

    def fixed(self, batches, batch, seed):
        rng = np.random.default_rng(seed)
        return [rng.integers(len(self.index), size=batch) for _ in range(batches)]


# ----------------------------------------------------------------------------- losses
def rollout_losses(wm, z_init, acts, target, norm, per_horizon=False, *, memory_init=None, loss_stride=1):
    """Multi-step blind rollout error and reverse (retention) error.
    z_init (B,3,D) may carry gradient; target (B,T,D) is treated as constant."""
    steps = target.shape[1]
    pred, mem = wm.rollout_latents(z_init, acts[:, :HISTORY - 1 + steps], steps, memory_init)
    prediction_error = pred - target
    out = {'ms': prediction_error[:, loss_stride - 1::loss_stride].square().mean()}
    detail = {'ms_h': prediction_error.square().mean((0, 2)).detach()} if per_horizon else {}
    if mem is not None and getattr(wm.mem, 'rev_head', None) is not None:
        goal = ((z_init.detach() - norm[0]) / norm[1]).flatten(1)
        error = (wm.mem.rev_head(mem) - goal[:, None]).square()
        out['rev'] = error.mean()
        if per_horizon:
            spread = goal.var(0).mean().clamp_min(1e-8)
            detail['r2_h'] = (1 - error.mean((0, 2)) / spread).detach()
    return out, detail


def teacher_forced_loss(wm, z, acts, generator):
    """The team's 1-step objective on one random 4-frame window of the clip (keeps 1-step accuracy)."""
    start = int(torch.randint(0, z.shape[1] - HISTORY, (1,), generator=generator))
    act_emb = wm.base.action_encoder(acts[:, start:start + HISTORY])
    pred = wm.base.predict(z[:, start:start + HISTORY], act_emb)
    return (pred - z[:, start + 1:start + HISTORY + 1]).square().mean()


# ----------------------------------------------------------------------------- generic loop
def fit(settings, wm, groups, cfg, train_step, validate, out_dir, name):
    """AdamW + warmup/cosine. Keeps the best validation state; resumes from last.pt when present."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    updates, val_every = int(cfg['updates']), int(cfg['val_every'])
    optimizer = torch.optim.AdamW(groups, weight_decay=float(cfg['weight_decay']))
    base_lrs = [g['lr'] for g in optimizer.param_groups]
    params = [p for g in groups for p in g['params']]
    last = out_dir / 'last.pt'
    step, best, best_state, bad_rounds = 0, math.inf, None, 0
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=False)
        if saved.get('updates') == updates:
            wm.load_state_dict(saved['wm'])
            optimizer.load_state_dict(saved['optimizer'])
            step, best, best_state, bad_rounds = saved['step'], saved['best'], saved['best_state'], saved.get('bad_rounds', 0)
            log(f'{name}: resuming from update {step}')
    warmup = min(100, max(1, updates // 10))
    started = time.time()
    first = step
    stopped = None
    with (out_dir / 'training.jsonl').open('a') as handle:
        while step < updates:
            scale = min(1., (step + 1) / warmup) * .5 * (1 + math.cos(math.pi * max(0, step - warmup) / max(1, updates - warmup)))
            for group, lr in zip(optimizer.param_groups, base_lrs):
                group['lr'] = lr * scale
            optimizer.zero_grad(set_to_none=True)
            total, logs = train_step(step)
            if not torch.isfinite(total):
                raise FloatingPointError(f'{name}: nonfinite training loss at update {step}')
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            step += 1
            row = {'update': step, 'loss': float(total.detach()), **{k: float(v) for k, v in logs.items()}}
            if step % val_every == 0 or step == updates:
                values = validate()
                row.update({f'val_{k}': v for k, v in values.items() if isinstance(v, (int, float, bool))})
                eligible = values.get('eligible', True)
                if eligible and values['select'] < best:
                    best = values['select']
                    best_state = {k: v.detach().cpu().clone() for k, v in wm.state_dict().items()}
                bad_rounds = 0 if eligible else bad_rounds + 1
                tmp = last.with_suffix('.tmp')
                torch.save({'wm': wm.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step, 'best': best,
                            'best_state': best_state, 'updates': updates, 'bad_rounds': bad_rounds}, tmp)
                tmp.replace(last)
                rate = (step - first) / max(time.time() - started, 1e-6)
                text = f'{name}: update {step}/{updates} val_select {values["select"]:.5f} best {best:.5f} ({rate:.1f} it/s, ETA {(updates - step) / max(rate, 1e-6) / 60:.1f} min)'
                log(text)
                progress(settings, text)
                if bad_rounds >= 2:
                    stopped = 'representation collapse guard: latent std below the floor twice in a row'
                    log(f'{name}: stopping early ({stopped})')
            handle.write(json.dumps(row) + '\n')
            handle.flush()
            if stopped:
                break
    if best_state is None:
        raise RuntimeError(f'{name}: no validation round produced an eligible model')
    wm.load_state_dict(best_state)
    return {'best_select': best, 'updates_run': step, 'stopped_early': stopped}


def lr_groups(wm, cfg, train_base, train_encoder=False):
    for p in wm.base.parameters():
        p.requires_grad_(False)
    groups = []
    if train_encoder:
        params = list(wm.base.encoder.parameters()) + list(wm.base.projector.parameters())
        extra = getattr(wm.base, 'spatial_fusion', None)
        if extra is not None:
            params += list(extra.parameters())
        for p in params:
            p.requires_grad_(True)
        groups.append({'params': params, 'lr': float(cfg['lr_encoder'])})
    if train_base:
        params = (list(wm.base.predictor.parameters()) + list(wm.base.pred_proj.parameters())
                  + list(wm.base.action_encoder.parameters()))
        for p in params:
            p.requires_grad_(True)
        groups.append({'params': params, 'lr': float(cfg['lr_base'])})
    if wm.mem is not None and any(True for _ in wm.mem.parameters()):
        groups.append({'params': list(wm.mem.parameters()), 'lr': float(cfg['lr_mem'])})
    return [g for g in groups if g['params']]


def load_world_model(settings, init_from, kind, mem_cfg, inject, latent_dim, device, initial_feature='cls'):
    """Start from the baseline (init_from=None) or from one of our checkpoints."""
    if init_from is None:
        base, run_cfg, stats, model_config, _ = load_baseline(settings.baseline, device)
        mem = build_memory(kind, latent_dim, mem_cfg)
    else:
        ckpt = torch.load(init_from, map_location='cpu', weights_only=False)
        source, run_cfg, stats = unpack_checkpoint(ckpt, device)
        base, model_config = source.base, ckpt['model_config']
        same = kind == ckpt['memory']['kind'] and dict(mem_cfg) == dict(ckpt['memory']['cfg'])
        mem = source.mem if same else build_memory(kind, latent_dim, mem_cfg)
    wm = MemoryWorldModel(base, mem, inject, initial_feature).to(device)
    wm.eval()  # BatchNorm uses running statistics and dropout is off: the same mode as evaluation rollouts
    return wm, run_cfg, stats, model_config


def finish(settings, name, wm, model_config, run_cfg, stats, kind, mem_cfg, norm_meta, default_view, metrics, meta):
    final = settings.path('models', f'{name}.pt')
    ckpt = pack_checkpoint(wm, model_config, run_cfg, stats, kind, mem_cfg,
                           {'mean': norm_meta['mean'], 'std': norm_meta['std']}, default_view,
                           {'name': name, **meta, 'parameters': {
                               'base': sum(p.numel() for p in wm.base.parameters()),
                               'memory': sum(p.numel() for p in wm.mem.parameters()) if wm.mem is not None else 0}})
    tmp = final.with_suffix('.tmp')
    torch.save(ckpt, tmp)
    tmp.replace(final)
    write_json(settings.out / 'train' / name / 'final_metrics.json', metrics)
    resume_file = settings.out / 'train' / name / 'last.pt'
    if resume_file.exists():  # only needed while training is unfinished
        resume_file.unlink()
    return final


# ----------------------------------------------------------------------------- stages on cached latents
def evaluate_latents(wm, data, index_batches, horizon, norm):
    sums = {}
    detail_sum = {}
    with torch.no_grad():
        for index in index_batches:
            z, acts, memory_init = data.batch(index)
            out, detail = rollout_losses(wm, z[:, :HISTORY], acts, z[:, HISTORY:HISTORY + horizon], norm,
                                         per_horizon=True, memory_init=memory_init)
            for k, v in out.items():
                sums[k] = sums.get(k, 0.) + float(v) / len(index_batches)
            for k, v in detail.items():
                detail_sum[k] = detail_sum.get(k, 0.) + v.double().cpu().numpy() / len(index_batches)
    return sums, {k: v.tolist() for k, v in detail_sum.items()}


def train_latent(settings, name, stage_key, kind, mem_cfg, init_from, train_base, inject, weights, default_view,
                 horizon=None, train=True, note='', *, patch_cache=None, loss_stride=1):
    """Returns the path of models/<name>.pt (skips work that is already finished)."""
    final = settings.out / 'models' / f'{name}.pt'
    metrics_path = settings.out / 'train' / name / 'final_metrics.json'
    if final.exists() and metrics_path.exists():
        log(f'{name}: already finished, skipping')
        return final
    cfg = settings.cfg[stage_key]
    horizon = int(horizon or cfg.get('horizon') or settings.cfg['horizon'])
    if not 1 <= loss_stride <= horizon:
        raise ValueError(f'loss_stride={loss_stride} must be between 1 and {horizon}.')
    device = settings.device
    seed_all(int(settings.cfg['seed']))
    meta = read_json(settings.out / 'cache' / 'meta.json')
    initial_feature = 'patchmax' if patch_cache is not None else 'cls'
    wm, run_cfg, stats, model_config = load_world_model(settings, init_from, kind, mem_cfg, inject,
                                                        meta['latent_dim'], device, initial_feature)
    norm = (torch.tensor(meta['mean'], device=device, dtype=torch.float32), torch.tensor(meta['std'], device=device, dtype=torch.float32))
    seq_len = HISTORY + horizon
    val = LatentData(settings.out / 'cache', 'model_val', meta['episodes']['model_val'], seq_len, stats, device, patch_cache)
    val_index = val.fixed(int(cfg['val_batches']), int(cfg['batch']), int(settings.cfg['seed']) + 10000)
    groups = lr_groups(wm, cfg, train_base) if train else []
    active = {k: float(v) for k, v in weights.items() if float(v) > 0}

    def select_value(values):
        return sum(active.get(f'w_{k}', 0.) * v for k, v in values.items())

    summary = {'trained': False}
    if groups:
        data = LatentData(settings.out / 'cache', 'model_train', meta['episodes']['model_train'], seq_len, stats, device, patch_cache)
        generator = torch.Generator().manual_seed(int(settings.cfg['seed']))
        log(f'{name}: {len(data.starts)} train windows, {len(val.starts)} val windows, horizon {horizon}, weights {active}')

        def train_step(step):
            if stage_key == 'stage3cd':
                generator.manual_seed(int(settings.cfg['seed']) + step)
            z, acts, memory_init = data.sample(int(cfg['batch']), generator)
            out, _ = rollout_losses(wm, z[:, :HISTORY], acts, z[:, HISTORY:], norm,
                                   memory_init=memory_init, loss_stride=loss_stride)
            if active.get('w_tf'):
                out['tf'] = teacher_forced_loss(wm, z, acts, generator)
            total = sum(active[f'w_{k}'] * v for k, v in out.items() if f'w_{k}' in active)
            return total, {k: v.detach() for k, v in out.items()}

        def validate():
            values, _ = evaluate_latents(wm, val, val_index, horizon, norm)
            return {**values, 'select': select_value(values)}

        summary = {'trained': True, **fit(settings, wm, groups, cfg, train_step, validate, settings.out / 'train' / name, name)}
    values, detail = evaluate_latents(wm, val, val_index, horizon, norm)
    metrics = {'name': name, 'stage': stage_key, 'horizon': horizon, 'kind': kind, 'inject': bool(wm.inject),
               'train_base': bool(train_base), 'weights': active, 'val': values, 'val_per_horizon': detail,
               'initial_feature': initial_feature, 'training_loss_horizons': list(range(loss_stride, horizon + 1, loss_stride)),
               'init_from': str(init_from) if init_from else 'baseline', 'note': note, **summary}
    return finish(settings, name, wm, model_config, run_cfg, stats, kind, mem_cfg, meta, default_view, metrics,
                  {'stage': stage_key, 'horizon': horizon, 'note': note})


def baseline_rollout_metrics(settings, horizons):
    """Blind-rollout latent MSE of the untouched baseline on model-val (reference for gate 2)."""
    target = settings.out / 'results' / 'baseline_rollout.json'
    if target.exists():
        return read_json(target)
    meta = read_json(settings.out / 'cache' / 'meta.json')
    device = settings.device
    wm, run_cfg, stats, _ = load_world_model(settings, None, 'none', {}, False, meta['latent_dim'], device)
    norm = (torch.tensor(meta['mean'], device=device), torch.tensor(meta['std'], device=device))
    result = {}
    for horizon in horizons:
        cfg = settings.cfg['stage2']
        val = LatentData(settings.out / 'cache', 'model_val', meta['episodes']['model_val'], HISTORY + horizon, stats, device)
        index = val.fixed(int(cfg['val_batches']), int(cfg['batch']), int(settings.cfg['seed']) + 10000)
        values, detail = evaluate_latents(wm, val, index, horizon, norm)
        result[str(horizon)] = {'ms': values['ms'], 'ms_h': detail['ms_h']}
    write_json(target, result)
    return result


# ----------------------------------------------------------------------------- stage 3b (pixels)
def train_pixels(settings, name, init_from, default_view, note=''):
    final = settings.out / 'models' / f'{name}.pt'
    metrics_path = settings.out / 'train' / name / 'final_metrics.json'
    if final.exists() and metrics_path.exists():
        log(f'{name}: already finished, skipping')
        return final
    from memorymaze_lewm.vendor.sigreg import SIGReg
    cfg = settings.cfg['stage3b']
    horizon = int(cfg['horizon'])
    grad_frames = int(cfg['grad_frames'])
    if grad_frames < HISTORY + 1:
        raise SystemExit('stage3b.grad_frames 는 4 이상이어야 합니다.')
    device = settings.device
    seed_all(int(settings.cfg['seed']))
    meta = read_json(settings.out / 'cache' / 'meta.json')
    ckpt = torch.load(init_from, map_location='cpu', weights_only=False)
    wm, run_cfg, stats, model_config = load_world_model(settings, init_from, ckpt['memory']['kind'], ckpt['memory']['cfg'],
                                                        ckpt['memory']['inject'], meta['latent_dim'], device)
    kind, mem_cfg = ckpt['memory']['kind'], ckpt['memory']['cfg']
    baseline_cfg = torch.load(settings.baseline, map_location='cpu', weights_only=False)['config']
    sigreg_weight = float(cfg['sigreg_weight'] if cfg.get('sigreg_weight') is not None else baseline_cfg.get('sigreg_weight', 0.09))
    projections = int(cfg['sigreg_projections'] if cfg.get('sigreg_projections') is not None else baseline_cfg.get('sigreg_projections', 1024))
    regularizer = SIGReg(num_proj=projections).to(device)
    norm = (torch.tensor(meta['mean'], device=device, dtype=torch.float32), torch.tensor(meta['std'], device=device, dtype=torch.float32))
    splits = read_json(settings.splits)['splits']
    seq_len = HISTORY + horizon
    log(f'{name}: loading raw frames into RAM (train {cfg["max_train_episodes"]}, val {cfg["max_val_episodes"]} episodes)')
    data = PixelData(splits['model_train'][:int(cfg['max_train_episodes'])], seq_len, stats)
    val = PixelData(splits['model_val'][:int(cfg['max_val_episodes'])], seq_len, stats)
    val_index = val.fixed(int(cfg['val_batches']), int(cfg['batch']), int(settings.cfg['seed']) + 10000)
    pre, _ = verified_preprocess(data.images[0], run_cfg['image_size'], device)
    use_amp = bool(cfg.get('amp')) and device.startswith('cuda')
    chunk = int(cfg['encode_chunk'])
    rng = np.random.default_rng(int(settings.cfg['seed']))
    weights = {'w_ms': float(cfg['w_ms']), 'w_rev': float(cfg['w_rev'])}

    def encode(images, grad):
        """uint8 (B,T,64,64,3) -> latents (B,T,D) float32."""
        b, t = images.shape[:2]
        flat = images.flatten(0, 1)
        parts = []
        with torch.set_grad_enabled(grad):
            for begin in range(0, len(flat), chunk if not grad else len(flat)):
                pixels = pre(flat[begin:begin + (chunk if not grad else len(flat))]).unsqueeze(0)
                with torch.autocast('cuda' if use_amp else 'cpu', dtype=torch.bfloat16, enabled=use_amp):
                    parts.append(wm.encode_frames(pixels)[0])
        return torch.cat(parts).float().reshape(b, t, -1)

    def losses(images, acts, per_horizon=False):
        images, acts = images.to(device), acts.to(device)
        emb = encode(images[:, :grad_frames], True)
        rest = encode(images[:, grad_frames:], False)
        truth = torch.cat([emb.detach(), rest], dim=1)
        act_emb = wm.base.action_encoder(acts[:, :HISTORY])
        one_step = (wm.base.predict(emb[:, :HISTORY], act_emb) - emb[:, 1:HISTORY + 1]).square().mean()
        reg = regularizer(emb.transpose(0, 1))
        out, detail = rollout_losses(wm, emb[:, :HISTORY], acts, truth[:, HISTORY:], norm, per_horizon)
        out.update(jepa=one_step, sigreg=reg)
        total = one_step + sigreg_weight * reg + sum(weights[f'w_{k}'] * out[k] for k in ('ms', 'rev') if k in out)
        return total, out, detail, float(emb.detach().std(dim=(0, 1)).mean())

    def measure():
        sums, detail_sum, spread = {}, {}, 0.
        with torch.no_grad():
            for picks in val_index:
                total, out, detail, std = losses(*val.batch(picks), per_horizon=True)
                sums['total'] = sums.get('total', 0.) + float(total) / len(val_index)
                for k, v in out.items():
                    sums[k] = sums.get(k, 0.) + float(v) / len(val_index)
                for k, v in detail.items():
                    detail_sum[k] = detail_sum.get(k, 0.) + v.double().cpu().numpy() / len(val_index)
                spread += std / len(val_index)
        return sums, {k: v.tolist() for k, v in detail_sum.items()}, spread

    initial, _, initial_std = measure()
    floor = max(1e-3, .1 * initial_std)
    log(f'{name}: initial val {initial} latent_std {initial_std:.4f} (collapse floor {floor:.4f}); '
        f'{len(data.index)} train windows, batch {cfg["batch"]}, amp {use_amp}')

    def train_step(step):
        total, out, _, std = losses(*data.sample(int(cfg['batch']), rng))
        return total, {**{k: v.detach() for k, v in out.items()}, 'latent_std': std}

    def validate():
        sums, _, std = measure()
        return {**sums, 'latent_std': std, 'eligible': bool(np.isfinite(std) and std >= floor), 'select': sums['total']}

    groups = lr_groups(wm, cfg, train_base=True, train_encoder=True)
    summary = fit(settings, wm, groups, cfg, train_step, validate, settings.out / 'train' / name, name)
    values, detail, std = measure()
    metrics = {'name': name, 'stage': 'stage3b', 'horizon': horizon, 'kind': kind, 'inject': bool(wm.inject),
               'val': values, 'val_per_horizon': detail, 'latent_std': std, 'initial_latent_std': initial_std,
               'collapse_floor': floor, 'initial_val': initial, 'init_from': str(init_from), 'note': note,
               'sigreg_weight': sigreg_weight, 'grad_frames': grad_frames, 'trained': True, **summary}
    return finish(settings, name, wm, model_config, run_cfg, stats, kind, mem_cfg, meta, default_view, metrics,
                  {'stage': 'stage3b', 'horizon': horizon, 'note': note, 'encoder_trained': True})
