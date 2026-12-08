"""CLI: train LeWM Transformer with the same 3-observed+5-blind objective."""
import argparse
from pathlib import Path
from .trainer import train


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--splits', required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--init-checkpoint', required=True)
    p.add_argument('--stop-after', type=int, default=None)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    out = Path(args.run_dir).resolve()
    if not out.name.startswith('lewm_ms_'):
        raise ValueError('Run directory must start with lewm_ms_')
    if 'baseline500_v2' in str(out):
        raise ValueError('Do not overwrite baseline artifact')
    train(args.config, args.splits, out, args.init_checkpoint, args.stop_after, args.resume)


if __name__ == '__main__':
    main()
