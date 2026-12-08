"""Entry point for R-LeWM training."""

import argparse
from pathlib import Path

from rlewm.trainer import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--pretrained-dir", default="data/pretrained/cube")
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, default=None)

    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()

    # Prevent accidental writes to the team's baseline artifacts.
    if "baseline" in run_dir.parts or "baseline500_v2" in str(run_dir):
        raise ValueError("R-LeWM must not write to a baseline directory")

    if not run_dir.name.startswith("rlewm_"):
        raise ValueError("Run directory name must start with 'rlewm_'")

    train(
        config_path=args.config,
        splits_path=args.splits,
        run_dir=run_dir,
        pretrained_dir=args.pretrained_dir if not (args.resume or args.init_checkpoint) else None,
        resume=args.resume,
        stop_after=args.stop_after,
        init_checkpoint=args.init_checkpoint,
    )


if __name__ == "__main__":
    main()
