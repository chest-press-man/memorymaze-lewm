#!/usr/bin/env python3
"""Measure whether predicted rollout latents approach the frozen encoder's train-data centroid.

Run in the memorymaze-lewm repository with its project Python environment.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from memorymaze_lewm.data import cached_episode, preprocess
from memorymaze_lewm.model import create_model


def train_reference(checkpoint, splits_path, device, samples_per_episode, batch_size, seed):
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = create_model(ckpt['model_config'])
    model.load_state_dict(ckpt['model'], strict=True)
    model.to(device).eval()
    image_size = ckpt['config']['image_size']
    with open(splits_path, encoding='utf-8') as f:
        paths = json.load(f)['splits']['model_train']
    rng = np.random.default_rng(seed)
    batches = []
    n = 0
    all_embeddings = []
    with torch.inference_mode():
        for p in paths:
            d = cached_episode(p)
            frames = d['image']
            if len(frames) < 3:
                raise ValueError(f'Not enough image frames in {p}')
            # Sample independent initial observations from training episodes only.
            starts = rng.integers(0, len(frames) - 2, size=samples_per_episode)
            for start in starts:
                pixels = preprocess(frames[int(start):int(start)+3], image_size)
                batches.append(pixels)
                if len(batches) >= batch_size:
                    stacked = torch.stack(batches).to(device)
                    z = model.encode({'pixels': stacked})['emb'][:, -1]
                    all_embeddings.append(z.float().cpu().numpy())
                    n += len(batches)
                    batches.clear()
        if batches:
            stacked = torch.stack(batches).to(device)
            z = model.encode({'pixels': stacked})['emb'][:, -1]
            all_embeddings.append(z.float().cpu().numpy())
            n += len(batches)
    z_train = np.concatenate(all_embeddings, axis=0).astype(np.float64)
    center = z_train.mean(axis=0)
    train_radial = float(np.linalg.norm(z_train-center, axis=-1).mean())
    print(f'Train reference: episodes={len(paths)} sampled_latents={n} '
          f'dim={center.size} train_mean_radius={train_radial:.4f}', flush=True)
    return center, train_radial, n


def metrics_for(path, center):
    with np.load(path, allow_pickle=False) as d:
        if 'latent' not in d.files or 'horizon' not in d.files:
            raise ValueError(f'Missing latent/horizon in {path}, keys={d.files}')
        latent = d['latent'].astype(np.float64)
        horizon = d['horizon'].astype(int)
    if latent.ndim != 2 or latent.shape[1] != center.shape[0]:
        raise ValueError(f'Wrong latent shape in {path}: {latent.shape}')
    data = {}
    for h in sorted(np.unique(horizon)):
        z = latent[horizon == h]
        mean_pred = z.mean(axis=0)
        centered = z - mean_pred
        data[int(h)] = {
            'n': len(z),
            'dist_pred_centroid_to_train_mean': float(np.linalg.norm(mean_pred-center)),
            'mean_individual_dist_to_train_mean': float(np.linalg.norm(z-center, axis=1).mean()),
            'mean_individual_dist_to_pred_centroid': float(np.linalg.norm(centered, axis=1).mean()),
            'feature_std_mean': float(z.std(axis=0).mean()),
        }
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='artifacts/baseline500_v2/inference.pt')
    p.add_argument('--splits', default='runs/rlewm_32frame_full_001/splits.json')
    p.add_argument('--lewm', default='runs/lewm_baseline_rollout')
    p.add_argument('--belief', default='runs/rlewm_belief_ms_5_final_rollout')
    p.add_argument('--lewm-multi5', default='runs/lewm_ms_5_final_rollout')
    p.add_argument('--out', default='runs/latent_mean_reversion_diagnostic')
    p.add_argument('--device', default='cuda')
    p.add_argument('--samples-per-episode', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--seed', type=int, default=2026)
    args = p.parse_args()
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Schedule on a GPU node or pass --device cpu.')
    if args.samples_per_episode < 1 or args.batch_size < 1:
        raise ValueError('samples-per-episode and batch-size must be positive')
    torch.set_num_threads(3)
    center, train_radius, samples = train_reference(
        args.checkpoint, args.splits, args.device,
        args.samples_per_episode, args.batch_size, args.seed)
    roots = {'LeWM': args.lewm, 'BeliefMulti5': args.belief, 'LeWMMulti5': args.lewm_multi5}
    records = []
    summaries = {}
    for name, root in roots.items():
        by_h = metrics_for(Path(root) / 'test.npz', center)
        summaries[name] = by_h
        h0 = by_h[0]
        for h, vals in by_h.items():
            row = {'model': name, 'horizon': h, **vals}
            row['centroid_distance_ratio_h0'] = (vals['dist_pred_centroid_to_train_mean'] /
                                                max(h0['dist_pred_centroid_to_train_mean'], 1e-12))
            records.append(row)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    payload = {'reference': {'checkpoint': args.checkpoint,
                             'splits': args.splits, 'sample_count': samples,
                             'train_mean_radius': train_radius,
                             'samples_per_episode': args.samples_per_episode,
                             'seed': args.seed}, 'metrics': summaries}
    with (out/'metrics.json').open('w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    np.save(out/'train_latent_mean.npy', center.astype(np.float32))
    print('\nCentroidDist: distance from predicted population mean to training-latent mean.')
    print('IndividualDist: mean Euclidean distance of each prediction to training-latent mean.')
    print('WithinRadius:  mean distance of predictions to their own centroid.')
    print('Small centroid distance alone does NOT establish MSE as the cause.\n')
    print(f"{'Model':<14} {'H':>3} {'N':>4} {'CentroidDist':>13} {'IndividualDist':>15} {'WithinRadius':>13}")
    for name, by_h in summaries.items():
        for h in [0,1,5,10,20,30,40,50]:
            if h not in by_h:
                continue
            x = by_h[h]
            print(f'{name:<14} {h:>3} {x["n"]:>4} '
                  f'{x["dist_pred_centroid_to_train_mean"]:>13.4f} '
                  f'{x["mean_individual_dist_to_train_mean"]:>15.4f} '
                  f'{x["mean_individual_dist_to_pred_centroid"]:>13.4f}')
    print(f'\nSaved: {out}/metrics.csv, {out}/metrics.json, {out}/train_latent_mean.npy')


if __name__ == '__main__':
    main()
