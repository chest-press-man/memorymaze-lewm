"""Run ONE preregistered arm inside an allocated GPU Job (never login node)."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=['control','a','b','c'],required=True)
    p.add_argument('--baseline-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    if args.out.exists():raise FileExistsError('Use a fresh arm directory; preserve old results')
    args.out.mkdir(parents=True)
    cfg=json.loads((root/f'configs/spatial_{args.arm}.json').read_text())
    if args.smoke:cfg.update(updates=10,validate_every=10)
    config=args.out/'config-input.json';config.write_text(json.dumps(cfg,indent=2))
    baseline=args.baseline_root/'runs/baseline500_001/inference.pt'
    splits=args.baseline_root/'data/splits.json'
    segments=args.baseline_root/'data/segments_reviewed.json'
    # Reuse fixed manifests in place; they contain valid baseline machine paths.
    def run(*tail):subprocess.run([sys.executable,'-m','memorymaze_lewm',*map(str,tail)],cwd=root,check=True)
    run('train','--config',config,'--splits',splits,'--run',args.out/'train',
        '--init-checkpoint',baseline,'--model-factory',f'memorymaze_lewm.spatial_dense:build_{args.arm}')
    inference=args.out/'inference.pt'
    run('export','--checkpoint',args.out/'train/checkpoints/best.pt','--out',inference)
    if args.smoke:
        from memorymaze_lewm.model import load_adapter
        from memorymaze_lewm.data import cached_episode
        import numpy as np
        adapter=load_adapter(inference,'cuda')
        seg=next(x for x in json.loads(segments.read_text())['segments'] if x['review_status']=='approved')
        d=cached_episode(seg['path']);t=seg['origin']
        z=adapter.rollout(d['image'][t-2:t+1],d['action'][t-1:t+1].astype(np.float32),d['action'][t+1:t+6].astype(np.float32))
        assert z.shape==(5,192) and np.isfinite(z).all()
        print('SMOKE_EXPORT_ROLLOUT_PASSED',flush=True)
        return
    run('rollout','--checkpoint',inference,'--segments',segments,'--out',args.out/'latents','--device','cuda')
    failures=json.loads((args.out/'latents/provenance.json').read_text())['failures']
    if failures:raise RuntimeError(f'{len(failures)} rollouts failed; do not report an unequal cohort')
    run('probe','--latents',args.out/'latents','--out',args.out/'probe')
    run('diagnose','--checkpoint',inference,'--segments',segments,'--out',args.out/'observed_diagnostic','--device','cuda')
    print('ARM_TRAIN_PROBE_DIAGNOSTIC_COMPLETE',args.arm,flush=True)


if __name__=='__main__':main()
