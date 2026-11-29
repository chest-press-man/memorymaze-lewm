"""Fail-closed audit of HERA's PUBLIC LeWM initialization (Stage 5-A).

No training or dataset access. The released *trained Memory Maze baseline* is
not an acceptable source for the controlled architecture comparison.

Run on a compute node, from the project root:
    python -m hera_model.verify_pretrained --pretrained data/pretrained/cube
"""

import argparse
import json
from pathlib import Path

import torch

from memorymaze_lewm.io import read_json, sha256, write_json
from memorymaze_lewm.pretrained import REVISION, WEIGHTS_SHA256

FACTORY = 'hera_model.hera:build_model'
HERA_EXTRA = {'memory_register', 'workspace_register'}
# Public cube model architecture used to initialize the published baseline.
# Only the action encoder input is intentionally changed from 25 to 6.
EXPECTED_PUBLIC_MODEL = {
    ('encoder', 'size'): 'tiny',
    ('encoder', 'patch_size'): 14,
    ('encoder', 'image_size'): 224,
    ('predictor', 'num_frames'): 3,
    ('predictor', 'input_dim'): 192,
    ('predictor', 'hidden_dim'): 192,
    ('predictor', 'output_dim'): 192,
    ('predictor', 'depth'): 6,
    ('predictor', 'heads'): 16,
    ('predictor', 'mlp_dim'): 2048,
    ('predictor', 'dim_head'): 64,
    ('predictor', 'dropout'): 0.1,
    ('predictor', 'emb_dropout'): 0.0,
    ('action_encoder', 'input_dim'): 25,
    ('action_encoder', 'emb_dim'): 192,
    ('projector', 'input_dim'): 192,
    ('projector', 'hidden_dim'): 2048,
    ('projector', 'output_dim'): 192,
    ('pred_proj', 'input_dim'): 192,
    ('pred_proj', 'hidden_dim'): 2048,
    ('pred_proj', 'output_dim'): 192,
}


def is_hera_extra(name):
    return name in HERA_EXTRA or name.startswith('anchor_reader.')


def validate_public_files(pretrained_dir):
    """Require the pinned, byte-identical public cube weights, never baseline.pt."""
    root = Path(pretrained_dir)
    config_file = root / 'config.json'
    weights_file = root / 'weights.pt'
    if not config_file.is_file() or not weights_file.is_file():
        raise FileNotFoundError(
            f'Expected PUBLIC LeWM config.json and weights.pt in {root}; '
            'first run: python -m memorymaze_lewm pretrained --out data/pretrained/cube'
        )
    actual = sha256(weights_file)
    if actual != WEIGHTS_SHA256:
        raise ValueError(
            f'Not the pinned public LeWM weights: expected sha256 '
            f'{WEIGHTS_SHA256}, found {actual}. Do not use baseline inference.pt.'
        )
    cfg = read_json(config_file)
    if not isinstance(cfg, dict):
        raise ValueError('Invalid public LeWM model config')
    for (section, field), value in EXPECTED_PUBLIC_MODEL.items():
        if cfg.get(section, {}).get(field) != value:
            raise ValueError(
                f'Public model config mismatch at {section}.{field}: '
                f'expected {value!r}, found {cfg.get(section, {}).get(field)!r}'
            )
    return cfg, actual


def inspect_transfer(model, model_config, provenance, public_weights, original_cfg):
    """Check every public backbone tensor is copied exactly, not approximately."""
    if model_config.get('_model_factory') != FACTORY:
        raise ValueError('Incorrect HERA model factory')
    if model_config['action_encoder']['input_dim'] != 6:
        raise ValueError('Memory Maze requires six-dimensional actions')
    if getattr(model.action_encoder, 'input_dim', None) != 6:
        raise ValueError('Model action encoder is not six-dimensional')
    if 'source_checkpoint' in provenance or provenance.get('original_action_dim') != original_cfg['action_encoder']['input_dim']:
        raise ValueError('Initialization provenance is inconsistent with public weights')
    model_weights = model.state_dict()
    extra = {key for key in model_weights if is_hera_extra(key)}
    if not extra or not HERA_EXTRA <= extra or not any(k.startswith('anchor_reader.') for k in extra):
        raise ValueError('Expected HERA register and Anchor Reader tensors missing')
    if extra & set(public_weights):
        raise ValueError('Public weights unexpectedly contain HERA-only parameters')
    action_reinitialized = original_cfg['action_encoder']['input_dim'] != 6
    if action_reinitialized and 'action_encoder' not in provenance.get('reinitialized', []):
        raise ValueError('Action encoder was not reported as reinitialized')

    should_match = {
        key for key in public_weights
        if not (action_reinitialized and key.startswith('action_encoder.'))
    }
    for key in sorted(should_match):
        if key not in model_weights:
            raise ValueError(f'Public backbone weight missing in HERA: {key}')
        if not torch.equal(model_weights[key].detach().cpu(), public_weights[key].detach().cpu()):
            raise ValueError(f'Public backbone weight was not copied unchanged: {key}')
    # Nothing in the destination backbone is allowed to silently remain random.
    allowed_new = extra | ({key for key in model_weights if key.startswith('action_encoder.')} if action_reinitialized else set())
    extra_backbone = set(model_weights) - set(public_weights) - extra
    if extra_backbone:
        raise ValueError(f'Unexpected new backbone parameters: {sorted(extra_backbone)[:8]}')
    if set(model_weights) - should_match - allowed_new:
        raise ValueError('Unaccounted-for public backbone parameter mismatch')
    if set(provenance.get('new_keys', [])) != extra:
        raise ValueError('Non-strict initial load omitted backbone keys or HERA-only keys')
    if set(provenance.get('unused_source_keys', [])):
        raise ValueError('Unexpected unused public backbone keys')

    return {
        'status': 'PASS',
        'initialization': 'PUBLIC_LeWM_only',
        'public_revision': REVISION,
        'factory': FACTORY,
        'public_backbone_tensors_verified': len(should_match),
        'hera_new_tensors': len(extra),
        'action_encoder_reinitialized_for_six_actions': action_reinitialized,
        'action_dim': 6,
        'note': 'Initialization audit only; NOT a training or long-horizon accuracy result.',
    }


def audit(pretrained_dir):
    original_cfg, digest = validate_public_files(pretrained_dir)
    # Import the large Transformer model only after the official hash passes.
    from memorymaze_lewm.model import initialize
    from hera_model.hera import HeraLeWM

    model, model_cfg, provenance = initialize(pretrained_dir, FACTORY)
    if not isinstance(model, HeraLeWM):
        raise TypeError('Factory did not create HeraLeWM')
    weights = torch.load(Path(pretrained_dir) / 'weights.pt', map_location='cpu', weights_only=True)
    result = inspect_transfer(model, model_cfg, provenance, weights, original_cfg)
    result['public_weights_sha256'] = digest
    result['pretrained_dir'] = str(Path(pretrained_dir).resolve())
    result['model_parameter_count'] = sum(p.numel() for p in model.parameters())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pretrained', type=Path, default=Path('data/pretrained/cube'))
    parser.add_argument('--out', type=Path, help='Optional Stage 5-A provenance audit JSON')
    args = parser.parse_args()
    report = audit(args.pretrained)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.out.exists():
            raise FileExistsError(f'Will not overwrite an existing audit: {args.out}')
        write_json(args.out, report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
