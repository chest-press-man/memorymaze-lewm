"""HERA integration smoke check on an allocated GPU, without dataset files.

This does NOT train a research model or measure long-term memory accuracy.
It temporarily warm-starts from the released baseline, checks one synthetic
forward/backward/optimizer step, restores a HERA checkpoint, and performs a
50-step blind LeWMAdapter rollout using synthetic initial RGB and actions.

Run from project root:
    python -m hera_model.verify_pipeline \
        --checkpoint artifacts/baseline500_v2/inference.pt --device cuda

All temporary checkpoint data are removed at the end. The original checkpoint
and the existing Baseline source files are never modified.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from hera_model.hera import HeraLeWM
from memorymaze_lewm.model import create_model, load_adapter
from memorymaze_lewm.train import loss_values
from memorymaze_lewm.vendor.sigreg import SIGReg

FACTORY = 'hera_model.hera:build_model'


def _actions(n):
    result = np.zeros((n, 6), dtype=np.float32)
    result[np.arange(n), np.arange(n) % 6] = 1.0
    return result


def run(checkpoint: Path, device: str, steps: int):
    if steps < 1:
        raise ValueError('steps must be >= 1')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: submit on a GPU compute node')
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    torch.set_num_threads(3)
    torch.manual_seed(123)
    raw = torch.load(checkpoint, map_location='cpu', weights_only=False)
    required = ('model', 'model_config', 'config', 'action_stats')
    if any(name not in raw for name in required):
        raise KeyError(f'Checkpoint must contain {required}')

    model_config = dict(raw['model_config'])
    model_config['_model_factory'] = FACTORY
    model = create_model(model_config)
    if not isinstance(model, HeraLeWM):
        raise TypeError('Configured factory did not build HeraLeWM')

    destination = model.state_dict()
    transferred = {
        name: tensor for name, tensor in raw['model'].items()
        if name in destination and destination[name].shape == tensor.shape
    }
    # Every baseline parameter should be transferred; HERA-only parameters
    # remain newly initialized. Do not hide accidental backbone mismatches.
    if len(transferred) != len(raw['model']):
        missing = sorted(set(raw['model']) - set(transferred))
        raise ValueError(f'Baseline checkpoint keys not transferred: {missing[:8]}')
    outcome = model.load_state_dict(transferred, strict=False)
    if outcome.unexpected_keys:
        raise ValueError(f'Unexpected source keys: {outcome.unexpected_keys}')
    model.to(device).train()

    batch = 2
    pixels = torch.randn(batch, 4, 3, 224, 224, device=device)
    actions = torch.from_numpy(np.stack([_actions(3), _actions(3)])).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-3)
    regularizer = SIGReg(num_proj=16).to(device)
    optim.zero_grad(set_to_none=True)
    loss, mse, reg, latent_std = loss_values(model, pixels, actions, regularizer, 0.09)
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite HERA training loss')
    loss.backward()
    reader_grad = model.anchor_reader.attn.in_proj_weight.grad
    if reader_grad is None or not torch.isfinite(reader_grad).all():
        raise RuntimeError('No finite gradient reached the Anchor Memory reader')
    reader_grad_l1 = float(reader_grad.detach().abs().sum().item())
    if reader_grad_l1 <= 0:
        raise RuntimeError('Anchor Memory reader received ZERO gradient')
    before = model.anchor_reader.attn.in_proj_weight.detach().clone()
    optim.step()
    if torch.equal(before, model.anchor_reader.attn.in_proj_weight):
        raise RuntimeError('Optimizer step did not update the Anchor Memory reader')

    model.eval()
    del pixels, actions, loss, mse, reg, latent_std, optim
    model.reset_episode()

    with tempfile.TemporaryDirectory(prefix='hera_stage4_smoke_') as directory:
        # This is a TEMPORARY HERA smoke checkpoint, not a trained research run.
        path = Path(directory) / 'hera_smoke.pt'
        torch.save({
            'model': model.state_dict(),
            'model_config': model_config,
            'config': raw['config'],
            'action_stats': raw['action_stats'],
        }, path)
        adapter = load_adapter(path, device=device)
        if not isinstance(adapter.model, HeraLeWM):
            raise TypeError('Strict checkpoint reload returned wrong model class')
        if adapter.model.anchor_memory is not None:
            raise RuntimeError('Episode memory must not be stored in checkpoint')

        initial_rgb = np.zeros((3, 64, 64, 3), dtype=np.uint8)
        initial_rgb[0, 8:28, 10:34, 0] = 255
        initial_rgb[1, 14:35, 15:39, 1] = 200
        initial_rgb[2, 18:42, 22:46, 2] = 170

        z0 = adapter.initial_latent(initial_rgb)
        initial_bank = adapter.model.anchor_memory['patch_tokens'].clone()
        reads = []
        hook = adapter.model.anchor_reader.register_forward_hook(
            lambda _module, args, _result: reads.append(args[0].shape)
        )
        try:
            future = adapter.rollout(initial_rgb, _actions(2), _actions(steps))
        finally:
            hook.remove()

        expected_dim = raw['config'].get('latent_dim', model.predictor.output_dim)
        if z0.shape != (expected_dim,) or future.shape != (steps, expected_dim):
            raise ValueError(f'Unexpected latent shapes {z0.shape}, {future.shape}')
        if not np.isfinite(z0).all() or not np.isfinite(future).all():
            raise FloatingPointError('Nonfinite latent in 50-step blind rollout')
        if len(reads) != steps:
            raise RuntimeError(f'Memory reader called {len(reads)} times, expected {steps}')
        torch.testing.assert_close(
            adapter.model.anchor_memory['patch_tokens'], initial_bank
        )
        adapter.reset_episode()
        if adapter.model.anchor_memory is not None:
            raise RuntimeError('Anchor Memory not cleared after episode reset')

    result = {
        'status': 'PASS',
        'device': str(device),
        'torch': torch.__version__,
        'cuda_build': torch.version.cuda,
        'baseline_keys_transferred': len(transferred),
        'new_hera_keys': len(outcome.missing_keys),
        'reader_gradient_l1': reader_grad_l1,
        'optimizer_step': 'PASS',
        'hera_checkpoint_strict_reload': 'PASS',
        'initial_latent_shape': list(z0.shape),
        'future_latents_shape': list(future.shape),
        'anchor_read_calls': len(reads),
        'anchor_unchanged_during_rollout': True,
        'episode_reset': 'PASS',
        'note': 'Synthetic integration smoke only; NOT a memory-accuracy evaluation.',
    }
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path,
                        default=Path('artifacts/baseline500_v2/inference.pt'))
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--steps', type=int, default=50)
    args = parser.parse_args()
    run(args.checkpoint, args.device, args.steps)


if __name__ == '__main__':
    main()
