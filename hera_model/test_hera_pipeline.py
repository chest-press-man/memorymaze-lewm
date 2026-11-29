"""Integration checks for the EXISTING LeWM trainer/adapter with HERA.

All tests use small synthetic observations; no Memory Maze dataset or GPU is
required. The official ViT and released checkpoint are checked separately by
verify_pipeline.py on an allocated GPU job.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hera_model.hera import HeraLeWM
from hera_model.test_hera_model import (
    activate_backbone_attention,
    example_batch,
    make_tiny_parts,
)
from memorymaze_lewm.vendor.lewm import LeWM
from memorymaze_lewm.vendor.sigreg import SIGReg


def test_official_loss_resets_window_and_updates_anchor_reader():
    from memorymaze_lewm.train import loss_values

    model = HeraLeWM(**make_tiny_parts()).train()
    activate_backbone_attention(model)
    previous_pixels, _ = example_batch()
    model.encode({'pixels': previous_pixels + 1})
    stale_bank = model.anchor_memory['patch_tokens'].detach().clone()

    pixels, actions = example_batch()
    pixels = pixels + 0.37
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.anchor_reader.attn.in_proj_weight.detach().clone()
    loss, mse, sigreg, std = loss_values(
        model, pixels, actions, SIGReg(num_proj=8), 0.09
    )
    assert model.anchor_memory is not None
    assert not torch.equal(stale_bank, model.anchor_memory['patch_tokens'])
    assert all(torch.isfinite(x) for x in (loss, mse, sigreg, std))
    optim.zero_grad(set_to_none=True)
    loss.backward()
    grad = model.anchor_reader.attn.in_proj_weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    optim.step()
    assert not torch.equal(before, model.anchor_reader.attn.in_proj_weight)


def _dummy_images(seed):
    return np.random.default_rng(seed).integers(0, 256, (3, 64, 64, 3), dtype=np.uint8)


def _actions(n):
    # Raw six-way one-hot actions as expected by LeWMAdapter.
    actions = np.zeros((n, 6), dtype=np.float32)
    actions[np.arange(n), np.arange(n) % 6] = 1.0
    return actions


def test_official_adapter_retains_anchor_for_50_steps_and_resets_next_segment():
    from memorymaze_lewm.model import LeWMAdapter

    model = HeraLeWM(**make_tiny_parts()).eval()
    activate_backbone_attention(model)
    adapter = LeWMAdapter(
        model, {'history': 3, 'image_size': 8},
        {'mean': [0.] * 6, 'std': [1.] * 6},
    )
    images = _dummy_images(2)
    z0 = adapter.initial_latent(images)
    first_anchor = model.anchor_memory['patch_tokens'].clone()

    calls = []
    hook = model.anchor_reader.register_forward_hook(
        lambda _mod, args, _out: calls.append(args[0].shape)
    )
    future = adapter.rollout(images, _actions(2), _actions(50))
    hook.remove()

    assert z0.shape == (6,)
    assert future.shape == (50, 6)
    assert np.isfinite(future).all()
    assert len(calls) == 50
    assert all(shape[0] == 1 for shape in calls)
    torch.testing.assert_close(model.anchor_memory['patch_tokens'], first_anchor)

    images2 = _dummy_images(3)
    adapter.rollout(images2, _actions(2), _actions(2))
    assert not torch.equal(first_anchor, model.anchor_memory['patch_tokens'])
    model.reset_episode()
    assert model.anchor_memory is None


def test_official_checkpoint_adapter_strict_restore(tmp_path, monkeypatch):
    import memorymaze_lewm.model as model_api

    model = HeraLeWM(**make_tiny_parts()).eval()
    cfg = {'_model_factory': 'hera_model.hera:build_model'}
    ckpt_path = tmp_path / 'hera.pt'
    torch.save({
        'model': model.state_dict(),
        'model_config': cfg,
        'config': {'history': 3, 'image_size': 8},
        'action_stats': {'mean': [0.] * 6, 'std': [1.] * 6},
    }, ckpt_path)
    # This narrow stub substitutes ONLY the huge real ViT constructor. It still
    # exercises the unchanged official strict checkpoint loader and adapter.
    monkeypatch.setattr(model_api, 'create_model', lambda _cfg: HeraLeWM(**make_tiny_parts()))
    restored = model_api.load_adapter(ckpt_path, device='cpu')
    assert isinstance(restored.model, HeraLeWM)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.model.state_dict()[key])
    result = restored.rollout(_dummy_images(4), _actions(2), _actions(3))
    assert result.shape == (3, 6)
    assert np.isfinite(result).all()


def _write_episode(path, seed):
    rng = np.random.default_rng(seed)
    n = 9
    images = rng.integers(0, 256, size=(n, 64, 64, 3), dtype=np.uint8)
    action = np.zeros((n, 6), dtype=np.float32)
    action[1:] = _actions(n - 1)
    target_pos = np.broadcast_to(
        np.array([[3., 4.], [5., 6.], [7., 8.]], dtype=np.float32),
        (n, 3, 2),
    ).copy()
    np.savez_compressed(
        path, image=images, action=action,
        targets_vec=np.zeros((n, 3, 2), dtype=np.float32),
        targets_pos=target_pos,
        reset=np.zeros(n, dtype=bool),
        terminal=np.zeros(n, dtype=bool),
    )


def test_official_trainer_checkpoint_and_resume(tmp_path, monkeypatch):
    import memorymaze_lewm.train as train_api

    dataset = tmp_path / 'synthetic'
    dataset.mkdir()
    splits = {}
    for i, split in enumerate(('model_train', 'model_val', 'probe_train', 'probe_val', 'test')):
        path = dataset / f'{split}.npz'
        _write_episode(path, 11 + i)
        splits[split] = [str(path)]
    split_path = tmp_path / 'splits.json'
    split_path.write_text(json.dumps({'splits': splits}), encoding='utf-8')
    cfg = {
        'history': 3, 'frameskip': 1, 'seed': 42, 'batch_size': 2,
        'updates': 2, 'learning_rate': 5e-4, 'weight_decay': 0.001,
        'sigreg_weight': 0.09, 'sigreg_projections': 8,
        'validate_every': 1, 'validation_batches': 0,
        'validation_each_episode': True,
        'threads': 1, 'device': 'cpu', 'image_size': 8,
        'purpose': 'synthetic-HERA-integration-only',
    }
    cfg_path = tmp_path / 'config.json'
    cfg_path.write_text(json.dumps(cfg), encoding='utf-8')
    source = LeWM(**make_tiny_parts())
    init_path = tmp_path / 'baseline_synthetic.pt'
    torch.save({'model': source.state_dict(), 'model_config': {'synthetic': True}}, init_path)
    # Preserve the official trainer, swapping just the large model factory.
    monkeypatch.setattr(train_api, 'create_model', lambda _cfg: HeraLeWM(**make_tiny_parts()))
    run = tmp_path / 'run'
    best = train_api.train(
        cfg_path, split_path, run,
        init_checkpoint=init_path,
        model_factory='hera_model.hera:build_model',
        stop_after=1,
    )
    assert best.is_file()
    ckpt = torch.load(run / 'checkpoints' / 'last.pt', map_location='cpu', weights_only=False)
    assert ckpt['update'] == 1
    assert ckpt['model_config']['_model_factory'] == 'hera_model.hera:build_model'
    assert ckpt['initialization']['source_checkpoint'] == str(init_path.resolve())
    assert any(k.startswith('anchor_reader.') for k in ckpt['model'])

    train_api.train(
        cfg_path, split_path, run,
        resume=True,
        model_factory='hera_model.hera:build_model',
        stop_after=2,
    )
    restored = torch.load(run / 'checkpoints' / 'last.pt', map_location='cpu', weights_only=False)
    assert restored['update'] == 2
    model = HeraLeWM(**make_tiny_parts())
    model.load_state_dict(restored['model'], strict=True)
    assert (run / 'checkpoints' / 'best.pt').is_file()
    assert len((run / 'training.jsonl').read_text(encoding='utf-8').splitlines()) == 2
