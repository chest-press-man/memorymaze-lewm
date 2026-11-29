"""Controlled HERA training entrypoint: ONLY public LeWM initialization.

Uses the unmodified official Memory Maze trainer and baseline500 settings.
The --init-checkpoint warm-start path is deliberately NOT exposed here.

Before data are ready, run `python -m hera_model.verify_pretrained` only.
"""

import argparse
import json
from pathlib import Path

import torch

from memorymaze_lewm.io import read_json
from memorymaze_lewm.pretrained import WEIGHTS_SHA256
from hera_model.verify_pretrained import FACTORY, audit

# Documented baseline500-v2 training conditions. A changed value is a separate
# experimental condition, not the controlled comparison in this stage.
EXPECTED = {
    'history': 3,
    'image_size': 224,
    'frameskip': 1,
    'seed': 42,
    'batch_size': 16,
    'updates': 10000,
    'learning_rate': 5e-5,
    'weight_decay': 0.001,
    'sigreg_weight': 0.09,
    'sigreg_projections': 1024,
    'validate_every': 250,
    'validation_batches': 0,
    'validation_each_episode': True,
    'threads': 3,
    'device': 'cuda',
}


def validate_training_config(cfg):
    mismatches = {
        key: {'expected': expected, 'found': cfg.get(key)}
        for key, expected in EXPECTED.items() if cfg.get(key) != expected
    }
    if mismatches:
        raise ValueError('Non-baseline500 training settings: ' + json.dumps(mismatches))


def validate_resume(run):
    """Disallow resuming a warm-started HERA run under the controlled label."""
    run = Path(run)
    checkpoint_path = run / 'checkpoints' / 'last.pt'
    metadata_path = run / 'config.json'
    if not checkpoint_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError('Cannot resume without last.pt and original run/config.json')
    metadata = read_json(metadata_path)
    if metadata.get('pretrained_weights_hash') != WEIGHTS_SHA256:
        raise ValueError('Resume source does not match pinned public LeWM weights')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    source = checkpoint.get('initialization', {})
    if ('source_checkpoint' in source or 'transferred_keys' not in source
            or source.get('source') is None):
        raise ValueError('This run was not initialized from public LeWM weights')
    if checkpoint.get('model_config', {}).get('_model_factory') != FACTORY:
        raise ValueError('This checkpoint is not the HERA controlled model')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/baseline500.json'))
    parser.add_argument('--splits', type=Path, default=Path('data/splits.json'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--pretrained', type=Path,
                        help='Mandatory for new training; pinned PUBLIC cube directory')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int,
                        help='Temporary smoke test update count; full budget remains 10000')
    args = parser.parse_args()
    cfg = read_json(args.config)
    validate_training_config(cfg)
    if not args.splits.is_file():
        raise FileNotFoundError(f'Split manifest not ready: {args.splits}')
    if args.stop_after is not None and not 1 <= args.stop_after <= cfg['updates']:
        raise ValueError('--stop-after must be between 1 and 10000')
    if args.resume:
        if args.pretrained is not None:
            parser.error('Do not combine --resume and --pretrained')
        validate_resume(args.run)
    else:
        if args.pretrained is None:
            parser.error('--pretrained is required for a new controlled HERA run')
        if args.run.exists() and any(args.run.iterdir()):
            raise FileExistsError('New HERA run must use an empty output directory')
        print(json.dumps(audit(args.pretrained), ensure_ascii=False), flush=True)
    from memorymaze_lewm.train import train
    train(config_path=args.config, splits_path=args.splits, run_dir=args.run,
          pretrained_dir=args.pretrained if not args.resume else None,
          resume=args.resume, model_factory=FACTORY, stop_after=args.stop_after)


if __name__ == '__main__':
    main()
