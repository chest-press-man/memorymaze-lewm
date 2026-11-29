"""HERA stage 3 checks. Dummy ViT/6-block predictor tests run without GPU/data."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hera_model.hera import HeraLeWM
from memorymaze_lewm.vendor.lewm import LeWM
from memorymaze_lewm.vendor.module import Predictor


class TinyEncoder(nn.Module):
    def __init__(self, dim=6, patch_size=4):
        super().__init__()
        self.project = nn.Linear(3, dim)
        self.config = SimpleNamespace(patch_size=patch_size, hidden_size=dim)

    def forward(self, pixels, interpolate_pos_encoding=True):
        cls = self.project(pixels.mean(dim=(-2, -1))).unsqueeze(1)
        patches_rgb = F.avg_pool2d(pixels, kernel_size=self.config.patch_size)
        patches_rgb = patches_rgb.flatten(2).transpose(1, 2)
        patches = self.project(patches_rgb)
        return SimpleNamespace(last_hidden_state=torch.cat([cls, patches], dim=1))


def make_tiny_parts():
    return dict(
        encoder=TinyEncoder(),
        predictor=Predictor(
            num_frames=3, depth=6, heads=2, mlp_dim=24,
            input_dim=6, hidden_dim=6, output_dim=6,
            dim_head=3, dropout=0.0,
        ),
        action_encoder=nn.Linear(6, 6),
        projector=nn.Identity(),
        pred_proj=nn.Identity(),
    )


def activate_backbone_attention(model, gate=0.7):
    """The stock AdaLN-zero predictor starts with closed self-attention gates."""
    with torch.no_grad():
        dim = model.predictor.hidden_dim
        for block in model.predictor.transformer.layers:
            block.adaLN_modulation[-1].bias[2*dim:3*dim] = gate
            block.adaLN_modulation[-1].bias[5*dim:6*dim] = gate


def example_batch(batch=2):
    torch.manual_seed(49)
    return torch.rand(batch, 4, 3, 8, 8), torch.rand(batch, 3, 6)


def test_anchor_resets_and_has_no_checkpoint_state():
    model = HeraLeWM(**make_tiny_parts())
    keys = tuple(model.state_dict())
    pixels, actions = example_batch()
    model.encode({'pixels': pixels, 'action': actions})
    assert model.anchor_memory is not None
    model.reset_episode()
    assert model.anchor_memory is None
    assert tuple(model.state_dict()) == keys


def test_baseline_weight_transfer_and_cls_encoding_unchanged():
    parts = make_tiny_parts()
    baseline = LeWM(**deepcopy(parts)).eval()
    hera = HeraLeWM(**deepcopy(parts)).eval()
    source = baseline.state_dict()
    assert set(source).issubset(set(hera.state_dict()))
    assert any(k.startswith('anchor_reader.') for k in hera.state_dict() if k not in source)
    transferred = hera.load_state_dict(source, strict=False)
    assert not transferred.unexpected_keys
    assert set(transferred.missing_keys) == set(hera.state_dict()) - set(source)
    pixels, actions = example_batch()
    with torch.no_grad():
        b = baseline.encode({'pixels': pixels, 'action': actions})
        h = hera.encode({'pixels': pixels, 'action': actions})
        torch.testing.assert_close(h['emb'], b['emb'])
        torch.testing.assert_close(h['act_emb'], b['act_emb'])
        assert h['emb'].shape == (2, 4, 6)
        assert h['act_emb'].shape == (2, 3, 6)
        assert hera.predict(h['emb'][:, :3], h['act_emb']).shape == (2, 3, 6)


def test_anchor_patches_first_frame_and_positions_exact():
    parts = make_tiny_parts()
    baseline = LeWM(**deepcopy(parts)).eval()
    hera = HeraLeWM(**deepcopy(parts)).eval()
    hera.load_state_dict(baseline.state_dict(), strict=False)
    pixels, actions = example_batch()
    with torch.no_grad():
        hera.encode({'pixels': pixels, 'action': actions})
        expected = baseline.encoder(pixels[:, 0]).last_hidden_state[:, 1:]
        torch.testing.assert_close(hera.anchor_memory['patch_tokens'], expected)
        torch.testing.assert_close(hera.anchor_memory['positions'], torch.tensor([
            [0, 0], [0, 1], [1, 0], [1, 1]
        ]))
        assert hera.anchor_memory['patch_tokens'].shape == (2, 4, 6)


def test_anchor_ignores_later_frames_and_new_encode_replaces_window():
    model = HeraLeWM(**make_tiny_parts()).eval()
    first = torch.rand(2, 1, 3, 8, 8)
    tail = torch.rand(2, 3, 3, 8, 8)
    with torch.no_grad():
        model.encode({'pixels': torch.cat([first, tail], dim=1)})
        original = model.anchor_memory['patch_tokens'].clone()
        model.encode({'pixels': torch.cat([first, tail+1], dim=1)})
        torch.testing.assert_close(model.anchor_memory['patch_tokens'], original)
        model.encode({'pixels': torch.cat([first+2, tail], dim=1)})
        assert not torch.equal(model.anchor_memory['patch_tokens'], original)


def test_anchor_validates_patch_grid():
    model = HeraLeWM(**make_tiny_parts())
    with pytest.raises(ValueError, match='divisible by patch size'):
        model.encode({'pixels': torch.rand(2, 3, 3, 6, 6)})


def test_predict_requires_encode_and_batch_match():
    model = HeraLeWM(**make_tiny_parts())
    with pytest.raises(RuntimeError, match='requires encode'):
        model.predict(torch.randn(2, 3, 6), torch.randn(2, 3, 6))
    pixels, actions = example_batch()
    model.encode({'pixels': pixels, 'action': actions})
    with pytest.raises(ValueError, match='batch differs'):
        model.predict(torch.randn(1, 3, 6), torch.randn(1, 3, 6))
    with pytest.raises(ValueError, match='context exceeds'):
        model.predict(torch.randn(2, 4, 6), torch.randn(2, 4, 6))


def test_memory_reader_runs_once_after_block_three():
    model = HeraLeWM(**make_tiny_parts()).eval()
    pixels, actions = example_batch()
    out = model.encode({'pixels': pixels, 'action': actions})
    reads = []
    handle = model.anchor_reader.register_forward_hook(
        lambda _mod, args, result: reads.append((args[0].shape, result.shape))
    )
    with torch.no_grad():
        pred = model.predict(out['emb'][:, :3], out['act_emb'])
    handle.remove()
    assert pred.shape == (2, 3, 6)
    assert reads == [(torch.Size([2, 3, 6]), torch.Size([2, 3, 6]))]


def test_anchor_changes_predicted_output_after_memory_gates_open():
    model = HeraLeWM(**make_tiny_parts()).eval()
    activate_backbone_attention(model)
    pixels, actions = example_batch()
    with torch.no_grad():
        out = model.encode({'pixels': pixels, 'action': actions})
        pred_before = model.predict(out['emb'][:, :3], out['act_emb'])
        original = model.anchor_memory['patch_tokens']
        # Keep states/actions identical; only change the initial-image memory.
        model.anchor_memory['patch_tokens'] = original + torch.randn_like(original) * 10
        pred_after = model.predict(out['emb'][:, :3], out['act_emb'])
    assert torch.max((pred_before - pred_after).abs()) > 1e-6


def test_future_latents_and_actions_cannot_change_earlier_predictions():
    model = HeraLeWM(**make_tiny_parts()).eval()
    activate_backbone_attention(model)
    pixels, actions = example_batch()
    out = model.encode({'pixels': pixels, 'action': actions})
    z = out['emb'][:, :3].detach()
    a = out['act_emb'].detach()
    z_modified = z.clone()
    a_modified = a.clone()
    z_modified[:, 1:] += torch.randn_like(z_modified[:, 1:]) * 80
    a_modified[:, 1:] += torch.randn_like(a_modified[:, 1:]) * 80
    with torch.no_grad():
        expected = model.predict(z, a)
        changed = model.predict(z_modified, a_modified)
    torch.testing.assert_close(changed[:, 0], expected[:, 0], rtol=1e-5, atol=1e-5)
    assert not torch.allclose(changed[:, 2], expected[:, 2])


def test_gradient_reaches_memory_reader_and_initial_patch_encoder():
    model = HeraLeWM(**make_tiny_parts()).train()
    activate_backbone_attention(model)
    pixels, actions = example_batch()
    out = model.encode({'pixels': pixels, 'action': actions})
    # Detach input latents/actions to test specifically the anchor route.
    predicted = model.predict(out['emb'][:, :3].detach(), out['act_emb'].detach())
    loss = (predicted - torch.randn_like(predicted)).square().mean()
    loss.backward()
    for param in (
        model.encoder.project.weight,
        model.anchor_reader.attn.in_proj_weight,
        model.anchor_reader.position_projection.weight,
        model.memory_register,
        model.workspace_register,
    ):
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0


def test_full_hera_checkpoint_state_dict_roundtrip():
    model = HeraLeWM(**make_tiny_parts()).eval()
    restored = HeraLeWM(**make_tiny_parts()).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    pixels, actions = example_batch()
    with torch.no_grad():
        first = model.encode({'pixels': pixels, 'action': actions})
        second = restored.encode({'pixels': pixels, 'action': actions})
        torch.testing.assert_close(
            model.predict(first['emb'][:, :3], first['act_emb']),
            restored.predict(second['emb'][:, :3], second['act_emb']),
        )


def test_factory_real_model_forward_and_checkpoint_schema(tmp_path):
    pytest.importorskip('transformers')
    from memorymaze_lewm.model import create_model, initialize, load_adapter

    model, cfg, provenance = initialize(model_factory='hera_model.hera:build_model')
    assert isinstance(model, HeraLeWM)
    assert cfg['_model_factory'] == 'hera_model.hera:build_model'
    assert provenance['source'] == 'scratch'
    assert model.predictor.depth == 6
    model.eval()
    with torch.inference_mode():
        out = model.encode({
            'pixels': torch.zeros(1, 4, 3, 224, 224),
            'action': torch.zeros(1, 3, 6),
        })
        assert out['emb'].shape == (1, 4, 192)
        assert out['act_emb'].shape == (1, 3, 192)
        preds = model.predict(out['emb'][:, :3], out['act_emb'])
        assert preds.shape == (1, 3, 192)
        assert torch.isfinite(preds).all()
        assert model.anchor_memory['patch_tokens'].shape == (1, 256, 192)
        assert model.anchor_memory['positions'].shape == (256, 2)
        assert model.anchor_memory['positions'][-1].tolist() == [15, 15]

    same = create_model(cfg)
    assert isinstance(same, HeraLeWM)
    same.load_state_dict(model.state_dict(), strict=True)
    path = tmp_path/'hera_model.pt'
    torch.save({
        'model':model.state_dict(), 'model_config':cfg,
        'config':{'history':3,'image_size':224},
        'action_stats':{'mean':[0]*6,'std':[1]*6},
    }, path)
    adapter = load_adapter(path, device='cpu')
    assert isinstance(adapter.model, HeraLeWM)


def test_released_baseline_checkpoint_warmstarts_hera():
    pytest.importorskip('transformers')
    from memorymaze_lewm.model import create_model

    checkpoint_path = Path('artifacts/baseline500_v2/inference.pt')
    if not checkpoint_path.is_file():
        pytest.skip('Release checkpoint is not installed in artifacts/')

    released = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    cfg = dict(released['model_config'])
    cfg['_model_factory'] = 'hera_model.hera:build_model'
    hera = create_model(cfg)
    source = released['model']
    current = hera.state_dict()
    shared = {k:v for k,v in source.items() if k in current and current[k].shape == v.shape}
    assert len(shared) == len(source)
    transferred = hera.load_state_dict(shared, strict=False)
    assert not transferred.unexpected_keys
    assert set(transferred.missing_keys) == set(current) - set(source)
