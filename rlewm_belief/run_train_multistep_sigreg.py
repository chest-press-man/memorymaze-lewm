"""CLI for a 5-step autoregressive belief + predicted latent SIGReg experiment."""
import argparse
from pathlib import Path
from .trainer_multistep_sigreg import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--splits', required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--init-checkpoint', default=None)
    parser.add_argument('--pretrained-dir', default=None)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int, default=None)
    args = parser.parse_args()
    run = Path(args.run_dir).resolve()
    if not run.name.startswith('rlewm_belief_sigreg_') or 'baseline500_v2' in str(run):
        raise ValueError('Run directory must begin with rlewm_belief_sigreg_ and not overwrite baseline')
    train(config_path=args.config, splits_path=args.splits, run_dir=run,
          init_checkpoint=args.init_checkpoint, pretrained_dir=args.pretrained_dir,
          resume=args.resume, stop_after=args.stop_after)


if __name__ == '__main__':
    main()
