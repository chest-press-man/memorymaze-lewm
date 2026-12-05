"""Stage 0: encode every frame of the model-train / model-val episodes once with the frozen encoder."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .common import log, progress, read_json, sha256, write_json


def preprocess_device(images, size):
    """Same operations as memorymaze_lewm.data.preprocess, on the tensor's device.
    images: uint8 (N,64,64,3) tensor."""
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.v2 import functional as F
    x = images.movedim(-1, -3).float() / 255
    x[..., :2, :] = 0
    x[..., -2:, :] = 0
    x[..., :, :2] = 0
    x[..., :, -2:] = 0
    mean = x.new_tensor([.485, .456, .406]).view(3, 1, 1)
    std = x.new_tensor([.229, .224, .225]).view(3, 1, 1)
    return F.resize((x - mean) / std, [size, size], interpolation=InterpolationMode.BILINEAR, antialias=True)


def verified_preprocess(sample_images, size, device, tolerance=2e-3):
    """Return a device-side preprocess function only if it reproduces the team's CPU preprocess."""
    from memorymaze_lewm.data import preprocess as repo_preprocess
    sample = np.asarray(sample_images[:8])
    reference = repo_preprocess(sample, size)
    candidate = preprocess_device(torch.from_numpy(sample.copy()).to(device), size).float().cpu()
    difference = float((reference - candidate).abs().max())
    if candidate.shape == reference.shape and difference <= tolerance:
        log(f'preprocess: device version matches the repo version (max abs diff {difference:.2e})')
        return (lambda images: preprocess_device(torch.as_tensor(images).to(device), size)), difference
    log(f'preprocess: device version differs (max abs diff {difference:.2e}); using the repo CPU version')
    return (lambda images: repo_preprocess(np.asarray(torch.as_tensor(images).cpu()), size).to(device)), difference


@torch.inference_mode()
def encode_episode(base, pre, images, chunk):
    parts = []
    for begin in range(0, len(images), chunk):
        pixels = pre(images[begin:begin + chunk]).unsqueeze(0)
        parts.append(base.encode({'pixels': pixels})['emb'][0].float().cpu())
    return torch.cat(parts).numpy()


def build_cache(settings, base, run_cfg):
    from memorymaze_lewm.data import load_episode
    cfg = settings.cfg['cache']
    splits = read_json(settings.splits)['splits']
    limits = cfg.get('max_episodes') or {}
    splits = {s: (splits[s][:limits[s]] if limits.get(s) else splits[s]) for s in cfg['splits']}
    root = settings.out / 'cache'
    root.mkdir(parents=True, exist_ok=True)
    meta_path = root / 'meta.json'
    ckpt_hash = sha256(settings.baseline)
    if meta_path.exists() and read_json(meta_path).get('checkpoint_sha256') != ckpt_hash:
        raise SystemExit('cache 가 다른 체크포인트로 만들어졌습니다. 새 LEWM_OUT 폴더를 사용하세요.')
    pre = None
    total = sum(len(splits[s]) for s in cfg['splits'])
    done = 0
    frames = 0
    started = time.time()
    for split in cfg['splits']:
        target_dir = root / split
        target_dir.mkdir(exist_ok=True)
        for path in splits[split]:
            target = target_dir / (Path(path).stem + '.npz')
            done += 1
            if target.exists():
                continue
            d = load_episode(path)
            for key in ('reset', 'terminal'):
                if key not in d:
                    raise SystemExit(f'{path} 에 {key} 배열이 없습니다.')
            if pre is None:
                pre, _ = verified_preprocess(d['image'], run_cfg['image_size'], settings.device)
            z = encode_episode(base, pre, d['image'], int(cfg['chunk']))
            if not np.isfinite(z).all():
                raise SystemExit(f'{path} 의 latent 에 NaN/Inf 가 있습니다.')
            tmp = target.with_name(target.name + '.tmp')
            with tmp.open('wb') as handle:
                np.savez(handle, z=z.astype(np.float32), action=d['action'].astype(np.float32),
                         reset=d['reset'].astype(bool), terminal=d['terminal'].astype(bool))
            tmp.replace(target)
            frames += len(z)
            if done % 10 == 0 or done == total:
                rate = frames / max(time.time() - started, 1e-6)
                text = f'cache {done}/{total} episodes ({rate:.0f} frames/s)'
                log(text)
                progress(settings, text)
    # train-only statistics for the reverse-loss targets
    count = 0
    total_sum = None
    total_sq = None
    names = {}
    for split in cfg['splits']:
        names[split] = [Path(p).stem for p in splits[split]]
        if split != 'model_train':
            continue
        for name in names[split]:
            with np.load(root / split / f'{name}.npz') as f:
                z = f['z'].astype(np.float64)
            total_sum = z.sum(0) if total_sum is None else total_sum + z.sum(0)
            total_sq = (z * z).sum(0) if total_sq is None else total_sq + (z * z).sum(0)
            count += len(z)
    mean = total_sum / count
    std = np.sqrt(np.maximum(total_sq / count - mean ** 2, 1e-12))
    write_json(meta_path, {'checkpoint_sha256': ckpt_hash, 'checkpoint': str(settings.baseline),
                           'latent_dim': int(mean.shape[0]), 'train_frames': int(count), 'episodes': names,
                           'mean': mean.tolist(), 'std': np.maximum(std, 1e-6).tolist(),
                           'latent_std_mean': float(std.mean())})
    return read_json(meta_path)


@torch.inference_mode()
def build_patch_cache(settings, checkpoint):
    """Cache one max-pooled frozen encoder patch vector per existing cached frame."""
    from memorymaze_lewm.data import load_episode, preprocess
    from .adapter import unpack_checkpoint
    from .memory import pool_patch_frames

    root = settings.out / 'cache_patchmax'
    root.mkdir(exist_ok=True)
    meta = read_json(settings.out / 'cache' / 'meta.json')
    splits = read_json(settings.splits)['splits']
    provenance = {'feature': 'patchmax', 'checkpoint_sha256': sha256(checkpoint),
                  'cls_cache_sha256': sha256(settings.out / 'cache' / 'meta.json')}
    provenance_path = root / 'meta.json'
    if provenance_path.exists() and read_json(provenance_path) != provenance:
        raise SystemExit('The patch cache belongs to a different checkpoint or CLS cache.')
    write_json(provenance_path, provenance)

    pending = []
    for split in ('model_train', 'model_val'):
        paths = {Path(path).stem: path for path in splits[split]}
        folder = root / split
        folder.mkdir(exist_ok=True)
        for name in meta['episodes'][split]:
            target = folder / f'{name}.npy'
            if not target.exists():
                pending.append((paths[name], target))
    if not pending:
        return root

    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    world, run_cfg, _ = unpack_checkpoint(state, settings.device)
    chunk = int(settings.cfg['cache']['chunk'])
    for index, (path, target) in enumerate(pending, start=1):
        images = load_episode(path)['image']
        features = []
        for begin in range(0, len(images), chunk):
            pixels = preprocess(images[begin:begin + chunk], run_cfg['image_size'])
            pixels = pixels.unsqueeze(0).to(settings.device)
            features.append(pool_patch_frames(world.base, pixels, 'patchmax')[0].float().cpu())
        pooled = torch.cat(features).numpy()
        if pooled.shape != (len(images), meta['latent_dim']) or not np.isfinite(pooled).all():
            raise ValueError(f'Invalid patch features for {path}: {pooled.shape}')
        tmp = target.with_suffix('.tmp')
        with tmp.open('wb') as handle:
            np.save(handle, pooled, allow_pickle=False)
        tmp.replace(target)
        if index % 10 == 0 or index == len(pending):
            message = f'patchmax cache {index}/{len(pending)} remaining episodes encoded'
            log(message)
            progress(settings, message)
    return root
