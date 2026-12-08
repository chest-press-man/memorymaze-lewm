"""Compare prediction and spatial-loss gradients on frozen R-LeWM GRU.

Diagnostic only: loads an existing R-LeWM checkpoint, initializes the
new position head, evaluates matched batches, and never steps an optimizer.
"""
import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F

from memorymaze_lewm.io import read_json
from memorymaze_lewm.vendor.sigreg import SIGReg
from rlewm.model import build_model
from rlewm.train import loss_values
from rlewm.trainer import make_batch


def norm_and_cosine(pred_grads, spatial_grads):
    pred_flat = torch.cat([g.detach().reshape(-1) for g in pred_grads])
    spatial_flat = torch.cat([g.detach().reshape(-1) for g in spatial_grads])
    pred_norm = torch.linalg.vector_norm(pred_flat).item()
    spatial_norm = torch.linalg.vector_norm(spatial_flat).item()
    cosine = F.cosine_similarity(pred_flat, spatial_flat, dim=0).item()
    return pred_norm, spatial_norm, cosine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--splits', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--batches', type=int, default=3)
    args = parser.parse_args()

    cfg = read_json(args.config)
    split_data = read_json(args.splits)
    split_paths = split_data['splits']['model_train']
    if args.batches < 1:
        raise ValueError('--batches must be >= 1')

    torch.set_num_threads(int(cfg['threads']))
    torch.manual_seed(int(cfg['seed']))
    np.random.seed(int(cfg['seed']))
    rng = np.random.default_rng(int(cfg['seed']))

    device = cfg['device']
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = build_model(checkpoint['model_config'])
    incompatible = model.load_state_dict(checkpoint['model'], strict=False)
    expected_missing = {'position_head.weight', 'position_head.bias'}
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise RuntimeError(f'Unexpected model keys: {incompatible}')

    for param in model.base.parameters():
        param.requires_grad_(False)
    model = model.to(device).eval()
    regularizer = SIGReg(num_proj=cfg['sigreg_projections']).to(device)
    parameters = tuple(model.memory.parameters())
    stats = checkpoint['action_stats']
    object_id = int(cfg.get('spatial_object_id', 0))

    observed = []
    def capture(_module, _inputs, output):
        observed.append(output)

    hook = model.position_head.register_forward_hook(capture)
    try:
        for idx in range(args.batches):
            pixels, actions, positions = make_batch(
                split_paths, rng, cfg['batch_size'], stats, cfg['image_size'],
                history=cfg['history'], object_id=object_id,
            )
            pixels = pixels.to(device)
            actions = actions.to(device)
            positions = positions.to(device)

            observed.clear()
            total, prediction_mse, _reg, _std = loss_values(
                model, pixels, actions, regularizer,
                cfg['sigreg_weight'], target_positions=positions,
                spatial_weight=0.1,
            )
            if len(observed) != 1:
                raise RuntimeError(f'Expected one position-head call, got {len(observed)}')
            spatial_mse = F.mse_loss(observed[0], positions)
            if not torch.isfinite(total) or not torch.isfinite(spatial_mse):
                raise FloatingPointError('Nonfinite loss')

            pred_grads = torch.autograd.grad(
                prediction_mse, parameters, retain_graph=True,
                allow_unused=False,
            )
            spatial_grads = torch.autograd.grad(
                spatial_mse, parameters, retain_graph=False,
                allow_unused=False,
            )
            gp, gs, cos = norm_and_cosine(pred_grads, spatial_grads)
            print(f'Batch {idx+1}: pred_MSE={prediction_mse.item():.6f} '
                  f'spatial_MSE={spatial_mse.item():.6f} '
                  f'GRU_pred_grad={gp:.6g} '
                  f'GRU_spatial_grad_unweighted={gs:.6g} '
                  f'gradient_cosine={cos:.4f}', flush=True)
            for weight in (0.001, 0.01, 0.1):
                ratio = weight * gs / max(gp, 1e-30)
                print(f'  spatial_weight={weight:g}: '
                      f'weighted_spatial_GRU_grad / prediction_GRU_grad = {ratio:.4f}',
                      flush=True)
    finally:
        hook.remove()

if __name__ == '__main__':
    main()
