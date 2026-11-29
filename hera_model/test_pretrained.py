"""Fast, data-free Stage 5-A safety tests (can run on a CPU login-free job)."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hera_model import train_controlled as controlled
from hera_model import verify_pretrained as verification
from memorymaze_lewm.io import sha256


class FakeModel:
    def __init__(self, state):
        self._state = state
        self.action_encoder = SimpleNamespace(input_dim=6)

    def state_dict(self):
        return self._state


def test_public_backbone_must_be_byte_exact_and_hera_keys_new():
    public = {
        'encoder.weight': torch.arange(4, dtype=torch.float32),
        'predictor.weight': torch.ones(2),
        'action_encoder.patch_embed.weight': torch.ones(2, 25, 1),
    }
    current = {
        'encoder.weight': public['encoder.weight'].clone(),
        'predictor.weight': public['predictor.weight'].clone(),
        'action_encoder.patch_embed.weight': torch.zeros(2, 6, 1),
        'memory_register': torch.randn(1, 1, 2),
        'workspace_register': torch.randn(1, 1, 2),
        'anchor_reader.gate_logit': torch.tensor(-2.),
    }
    provenance = {
        'original_action_dim': 25,
        'reinitialized': ['action_encoder'],
        'new_keys': ['memory_register', 'workspace_register', 'anchor_reader.gate_logit'],
        'unused_source_keys': [],
    }
    cfg = {'_model_factory': verification.FACTORY, 'action_encoder': {'input_dim': 6}}
    original_cfg = {'action_encoder': {'input_dim': 25}}
    result = verification.inspect_transfer(FakeModel(current), cfg, provenance, public, original_cfg)
    assert result['public_backbone_tensors_verified'] == 2
    assert result['hera_new_tensors'] == 3
    assert result['action_encoder_reinitialized_for_six_actions']

    current['encoder.weight'] = current['encoder.weight'] + 1
    with pytest.raises(ValueError, match='not copied unchanged'):
        verification.inspect_transfer(FakeModel(current), cfg, provenance, public, original_cfg)


def test_pretrained_accepts_only_exact_pinned_weights(tmp_path, monkeypatch):
    folder = tmp_path / 'cube'
    folder.mkdir()
    public_model = json.loads((Path(__file__).resolve().parents[1] / 'memorymaze_lewm' / 'default_model.json').read_text())
    (folder / 'config.json').write_text(json.dumps(public_model))
    (folder / 'weights.pt').write_bytes(b'synthetic weights for verification unit test')
    monkeypatch.setattr(verification, 'WEIGHTS_SHA256', sha256(folder / 'weights.pt'))
    cfg, digest = verification.validate_public_files(folder)
    assert cfg['action_encoder']['input_dim'] == 25
    assert digest == sha256(folder / 'weights.pt')
    (folder / 'weights.pt').write_bytes(b'a modified wrong checkpoint')
    with pytest.raises(ValueError, match='Not the pinned public'):
        verification.validate_public_files(folder)
    monkeypatch.setattr(verification, 'WEIGHTS_SHA256', sha256(folder / 'weights.pt'))
    public_model['predictor']['dropout'] = 0.5
    (folder / 'config.json').write_text(json.dumps(public_model))
    with pytest.raises(ValueError, match='Public model config mismatch'):
        verification.validate_public_files(folder)


def test_stage5a_config_is_exact_baseline500():
    root = Path(__file__).resolve().parents[1]
    real = json.loads((root / 'configs' / 'baseline500.json').read_text())
    controlled.validate_training_config(real)
    real['updates'] = 20000
    with pytest.raises(ValueError, match='Non-baseline500'):
        controlled.validate_training_config(real)


def test_resume_rejects_warmstart(tmp_path):
    run = tmp_path / 'run'
    (run / 'checkpoints').mkdir(parents=True)
    (run / 'config.json').write_text(json.dumps({'pretrained_weights_hash': controlled.WEIGHTS_SHA256}))
    checkpoint = {
        'model_config': {'_model_factory': verification.FACTORY},
        'initialization': {'source_checkpoint': '/path/to/trained/baseline/inference.pt',
                           'transferred_keys': ['encoder.weight']},
    }
    torch.save(checkpoint, run / 'checkpoints' / 'last.pt')
    with pytest.raises(ValueError, match='not initialized from public'):
        controlled.validate_resume(run)


def test_resume_requires_public_hash(tmp_path):
    run = tmp_path / 'run'
    (run / 'checkpoints').mkdir(parents=True)
    (run / 'config.json').write_text(json.dumps({'pretrained_weights_hash': 'wrong'}))
    torch.save({'model_config': {'_model_factory': verification.FACTORY},
                'initialization': {'source': '/public', 'transferred_keys': []}},
               run / 'checkpoints' / 'last.pt')
    with pytest.raises(ValueError, match='pinned public'):
        controlled.validate_resume(run)


def test_resume_accepts_correct_public_provenance(tmp_path):
    run = tmp_path / 'run'
    (run / 'checkpoints').mkdir(parents=True)
    (run / 'config.json').write_text(json.dumps({'pretrained_weights_hash': controlled.WEIGHTS_SHA256}))
    torch.save({'model_config': {'_model_factory': verification.FACTORY},
                'initialization': {'source': '/public', 'transferred_keys': ['encoder.weight']}},
               run / 'checkpoints' / 'last.pt')
    controlled.validate_resume(run)
