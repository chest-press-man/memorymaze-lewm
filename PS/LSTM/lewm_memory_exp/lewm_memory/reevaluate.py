"""Evaluate completed arms from an existing run on a new seen manifest."""

import os
from collections import defaultdict
from pathlib import Path

from .common import Settings, read_json, setup_repo, sha256, write_json
from .evaluate import evaluate_arms
from .pipeline import baseline_arms, model_arm, report
from .preflight import run as preflight


def main():
    settings = Settings()
    source = Path(os.environ['LEWM_EVAL_SOURCE']).resolve()
    models = source / 'models'
    setup_repo(settings.repo)
    base, config, stats, _, _ = preflight(settings)
    evaluated = defaultdict(list)
    for key in read_json(settings.out / 'source-arms.json'):
        name, view = key.split('/')
        evaluated[name].append(view)
    if 'pred' not in evaluated.get('s0_baseline', []):
        raise SystemExit('Source run has no completed baseline evaluation.')

    arms = [arm for arm in baseline_arms(settings, base, config, stats) if arm['name'] in evaluated]
    for name, views in evaluated.items():
        if name.startswith('s0_'):
            continue
        if name == 's3b_copy3':
            from .adapter import ConstantAdapter, unpack_checkpoint
            import torch

            checkpoint = models / 's3b_unfreeze.pt'

            def make_copy():
                state = torch.load(checkpoint, map_location='cpu', weights_only=False)
                world, cfg, action_stats = unpack_checkpoint(state, settings.device)
                return ConstantAdapter(world.base, cfg, action_stats, settings.device, 'copy3')

            arms.append({'name': name, 'adapter': make_copy, 'views': {'full': (0, None)},
                         'meta': {'checkpoint': str(checkpoint), 'model': 'reference:copy3 of the stage-3b encoder'}})
        else:
            arms.append(model_arm(settings, name, views, models))
    evaluate_arms(settings, arms)
    report(settings)
    write_json(settings.out / 'results' / 'reevaluation.json', {
        'source_run': str(source), 'manifest_sha256': sha256(settings.manifest),
        'evaluated_views': [f'{arm["name"]}/{view}' for arm in arms for view in arm['views']],
    })


if __name__ == '__main__':
    main()
