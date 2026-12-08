"""Compare 5-step prediction-MSE and predicted-SIGReg gradients on ONE fixed batch.

Read-only diagnostic: never calls optimizer.step() or saves weights.
Run from memorymaze-lewm repo root with the project's Python environment.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from memorymaze_lewm.io import read_json
from memorymaze_lewm.vendor.sigreg import SIGReg
from rlewm_belief.model import build_model
from rlewm_belief.train_multistep_sigreg import recurrent_predictions
from rlewm_belief.trainer_multistep_sigreg import make_batch


def norm_and_dot(a, b):
    na2 = sum((x.double() ** 2).sum().item() for x in a)
    nb2 = sum((x.double() ** 2).sum().item() for x in b)
    dot = sum((x.double() * y.double()).sum().item() for x, y in zip(a, b))
    na, nb = math.sqrt(na2), math.sqrt(nb2)
    return na, nb, dot / (na * nb) if na > 0 and nb > 0 else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='runs/rlewm_belief_sigreg_009_smoke/checkpoints/last.pt')
    ap.add_argument('--splits', default='runs/rlewm_32frame_full_001/splits.json')
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    ap.add_argument('--batch-size', type=int, default=None)
    ap.add_argument('--seed', type=int, default=20261127)
    args = ap.parse_args()

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cp = Path(args.checkpoint)
    if not cp.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {cp}')
    ckpt = torch.load(cp, map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    model = build_model(ckpt['model_config'])
    model.load_state_dict(ckpt['model'], strict=True)
    for p in model.base.parameters():
        p.requires_grad_(False)
    model.to(args.device).eval()
    params = [p for p in model.parameters() if p.requires_grad]
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not params:
        raise RuntimeError('No trainable model parameters')

    split_rec = read_json(args.splits)
    paths = split_rec['splits']['model_train']
    batch_size = args.batch_size or cfg['batch_size']
    rng = np.random.default_rng(args.seed)
    pixels, acts = make_batch(paths, rng, batch_size, ckpt['action_stats'], cfg['image_size'], history=7)
    pixels = pixels.to(args.device)
    acts = acts.to(args.device)
    regularizer = SIGReg(num_proj=cfg['sigreg_projections']).to(args.device)

    # One forward pass and one sampled SIGReg projection set; compare all gradient
    # directions at precisely the same parameter values and input batch.
    with torch.no_grad():
        out = model.encode({'pixels': pixels, 'action': acts})
    predicted = recurrent_predictions(model, out['emb'], out['act_emb'])
    targets = out['emb'][:, 3:]
    if predicted.shape != targets.shape or predicted.shape[1] != 5:
        raise ValueError(f'Unexpected prediction/target shapes {predicted.shape}, {targets.shape}')
    mse = (predicted - targets).square().mean()
    reg = regularizer(predicted.transpose(0, 1).float())
    if not torch.isfinite(mse + reg):
        raise RuntimeError('Nonfinite loss')
    gm = torch.autograd.grad(mse, params, retain_graph=True, allow_unused=True)
    gs = torch.autograd.grad(reg, params, allow_unused=True)
    gm = [torch.zeros_like(p) if g is None else g.detach() for p, g in zip(params, gm)]
    gs = [torch.zeros_like(p) if g is None else g.detach() for p, g in zip(params, gs)]
    if not all(torch.isfinite(g).all() for g in gm + gs):
        raise RuntimeError('Nonfinite gradients')

    nm, ns, cos = norm_and_dot(gm, gs)
    print(f'Checkpoint update: {ckpt.get("update", "unknown")}')
    print(f'Batch: {batch_size} sequences x 8 frames; predicted {tuple(predicted.shape)}')
    print(f'MSE: {mse.item():.8f}; raw predicted SIGReg: {reg.item():.8f}')
    print(f'||grad_MSE||: {nm:.9g}; ||grad_SIGReg (raw)||: {ns:.9g}')
    print(f'Cosine(grad_MSE, grad_SIGReg): {cos:.6f}')
    for weight in [0.001, 0.01, 0.09]:
        weighted = ns * weight
        ratio = weighted / nm if nm else float('inf')
        total_norm = math.sqrt(nm*nm + weighted*weighted + 2*weight*nm*ns*cos) if math.isfinite(cos) else float('nan')
        print(f'lambda={weight:<5g} weighted_SIGReg_grad_norm={weighted:.9g} ratio_to_MSE={ratio:.6f} combined_grad_norm={total_norm:.9g}')

    for group in ['memory.', 'belief_to_latent.']:
        indices = [i for i, (n, _) in enumerate(named) if n.startswith(group)]
        if indices:
            mn, sn, cs = norm_and_dot([gm[i] for i in indices], [gs[i] for i in indices])
            print(f'{group}: MSE={mn:.9g}, SIGReg_raw={sn:.9g}, cosine={cs:.6f}, lambda0.09_ratio={(0.09*sn/mn if mn else float("inf")):.6f}')

    if ns == 0:
        print('WARNING: SIGReg gives zero gradient in this particular batch.')
    else:
        print('PASS: measured nonzero SIGReg gradient on the actual GRU and prediction head.')
    print('Read-only diagnostic completed: no optimizer step, no checkpoint modified.')


if __name__ == '__main__':
    main()
