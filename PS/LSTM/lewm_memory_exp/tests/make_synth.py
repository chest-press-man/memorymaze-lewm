"""Synthetic stand-in for the real setup (ONLY for checking that the scripts run end to end).

Creates, outside the team repository:
  - episodes in the team's NPZ format (an agent turning in an open room, one red ball),
  - splits.json, a seen manifest built with the team's own strict-candidate + auto-review code,
  - a small LeWM checkpoint in the team's inference format (image_size 56 for CPU speed).

usage: python tests/make_synth.py <repo_dir> <work_dir> [--frames 240] [--updates 150]"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True


def make_episode(rng, frames):
    turn = np.deg2rad(22.0)
    theta = rng.uniform(0, 2 * np.pi)
    agent = np.array([4.5, 4.5])
    phi = rng.uniform(0, 2 * np.pi)
    ball = agent + 2.5 * np.array([np.cos(phi), np.sin(phi)])
    others = np.array([[1.5, 1.5], [7.5, 1.5]])
    targets = np.stack([ball, others[0], others[1]])
    image = np.zeros((frames, 64, 64, 3), np.uint8)
    action = np.zeros((frames, 6), np.float32)
    vec = np.zeros((frames, 3, 2))
    rows, cols = np.mgrid[0:64, 0:64]
    direction = 1
    for t in range(frames):
        if t > 0:
            if rng.random() < 0.08:
                direction *= -1
            a = rng.choice([2, 3, 0, 4], p=[0.6, 0.1, 0.2, 0.1]) if direction > 0 else rng.choice([3, 2, 0, 4], p=[0.6, 0.1, 0.2, 0.1])
            action[t, a] = 1
            theta += turn if a == 2 else -turn if a == 3 else 0.0
        forward = np.array([np.cos(theta), np.sin(theta)])
        lateral = np.array([np.sin(theta), -np.cos(theta)])
        for k in range(3):
            delta = targets[k] - agent
            vec[t, k] = [delta @ lateral, delta @ forward]
        # background depends on heading so that latents carry ego-motion: grey wall stripes + floor
        shift = int((theta % (2 * np.pi)) / (2 * np.pi) * 64)
        stripes = (((cols + shift) // 8) % 2) * 40 + 70
        frame = np.stack([stripes * 0.9, stripes, stripes * 1.1], -1)
        frame[rows >= 34] = [95, 105, 95]
        x, y = vec[t, 0]
        if y > 0.05 and abs(x) / y < 0.8:
            u = 32 + 32 * (x / y) / 0.8
            r = max(3.0, 32 * 0.35 / y / 0.8) + 1.0
            frame[(rows - 42) ** 2 + (cols - u) ** 2 <= r * r] = [225, 30, 30]
        image[t] = np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
    reset = np.zeros(frames, bool)
    reset[0] = True
    return {'image': image, 'action': action, 'reset': reset, 'terminal': np.zeros(frames, bool), 'targets_vec': vec,
            'agent_pos': np.tile(agent, (frames, 1)), 'agent_dir': np.zeros((frames, 2)),
            'targets_pos': np.tile(targets, (frames, 1, 1)), 'target_pos': np.tile(ball, (frames, 1)),
            'target_color': np.tile([1.0, 0.1, 0.1], (frames, 1)), 'maze_layout': np.ones((frames, 9, 9), np.uint8)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('repo')
    parser.add_argument('work')
    parser.add_argument('--frames', type=int, default=240)
    parser.add_argument('--updates', type=int, default=150)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.repo).resolve()))
    import torch
    from memorymaze_lewm import seen_probe as sp
    from memorymaze_lewm.data import action_stats
    from memorymaze_lewm.io import read_json, write_json
    from memorymaze_lewm.model import create_model
    from memorymaze_lewm.train import loss_values, make_batch
    from memorymaze_lewm.vendor.sigreg import SIGReg

    work = Path(args.work).resolve()
    data = work / 'data'
    counts = {'model_train': 10, 'model_val': 4, 'probe_train': 24, 'probe_val': 10, 'test': 12}
    rng = np.random.default_rng(0)
    splits = {}
    index = 0
    for split, count in counts.items():
        folder = data / ('eval' if split == 'test' else 'train')
        folder.mkdir(parents=True, exist_ok=True)
        splits[split] = []
        for _ in range(count):
            path = folder / f'ep{index:04d}.npz'
            np.savez_compressed(path, **make_episode(rng, args.frames))
            splits[split].append(str(path))
            index += 1
    write_json(data / 'splits.json', {'splits': splits, 'counts': counts})
    sp.build_candidates(data / 'splits.json', work / 'seen' / 'candidates', {s: -1 for s in sp.SPLITS}, strict=True, sheet_fraction=0.0)
    write_json(work / 'seen' / 'decisions.json', {})
    result = sp.apply_review(work / 'seen' / 'candidates' / 'candidates.json', work / 'seen' / 'decisions.json',
                             work / 'seen' / 'seen_manifest.json', auto=True)
    per = {}
    for r in result['segments']:
        per.setdefault(r['split'], [0, 0])[r['seen_label']] += 1
    print('manifest segments (neg, pos) per split:', per)

    torch.manual_seed(0)
    cfg = read_json(Path(args.repo) / 'memorymaze_lewm' / 'default_model.json')
    cfg['encoder']['image_size'] = 56
    cfg['action_encoder']['input_dim'] = 6
    model = create_model(copy.deepcopy(cfg))
    stats = action_stats(splits['model_train'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
    regularizer = SIGReg(num_proj=256)
    batch_rng = np.random.default_rng(1)
    model.train()
    for step in range(args.updates):
        pixels, actions = make_batch(splits['model_train'], batch_rng, 16, stats, 56)
        optimizer.zero_grad()
        total, mse, reg, std = loss_values(model, pixels, actions, regularizer, 0.09)
        total.backward()
        optimizer.step()
        if step % 25 == 0 or step == args.updates - 1:
            print(f'baseline update {step}: mse {float(mse):.4f} sigreg {float(reg):.3f} latent_std {float(std):.3f}', flush=True)
    model.eval()
    (work / 'ckpt').mkdir(exist_ok=True)
    torch.save({'model': model.state_dict(), 'model_config': cfg, 'action_stats': stats, 'update': args.updates,
                'config': {'history': 3, 'image_size': 56, 'frameskip': 1, 'sigreg_weight': 0.09, 'sigreg_projections': 256},
                'initialization': {'source': 'synthetic smoke baseline'}}, work / 'ckpt' / 'inference.pt')
    print('wrote', work)


if __name__ == '__main__':
    main()
