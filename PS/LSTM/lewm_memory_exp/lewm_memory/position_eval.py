"""Compare B and the stage-2 model with the original team position Probe."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .common import build_base_model, read_json, setup_repo, write_json


def baseline_adapter(checkpoint, device):
    from memorymaze_lewm.model import LeWMAdapter

    model, _ = build_base_model(checkpoint['model_config'], checkpoint['model'])
    return LeWMAdapter(model.to(device), checkpoint['config'], checkpoint['action_stats'])


def stage2_adapter(checkpoint, device):
    from .adapter import MemoryAdapter, unpack_checkpoint

    world, config, stats = unpack_checkpoint(checkpoint, device)
    return MemoryAdapter(world, config, stats, device, 'pred')


def paired_metrics(baseline, improved, steps):
    from memorymaze_lewm.evaluate import episode_metrics

    def index(rows):
        pairs = list(zip(rows['segment'], rows['horizon']))
        if len(set(pairs)) != len(pairs):
            raise ValueError('Duplicate test segment/step.')
        return {pair: i for i, pair in enumerate(pairs)}

    base_index, model_index = index(baseline), index(improved)
    common = sorted(base_index.keys() & model_index.keys())
    if not common:
        raise ValueError('The models have no common test segments.')
    a = [base_index[pair] for pair in common]
    b = [model_index[pair] for pair in common]
    for key in ('episode', 'source_step', 'object_id', 'target'):
        if not np.array_equal(baseline[key][a], improved[key][b]):
            raise ValueError(f'Matched test rows disagree on {key}.')
    episodes, horizons = baseline['episode'][a], baseline['horizon'][a]
    base_err, model_err = baseline['error'][a], improved['error'][b]
    return {
        'baseline': episode_metrics(base_err, episodes, horizons, steps),
        'stage2': episode_metrics(model_err, episodes, horizons, steps),
        'stage2_minus_baseline': episode_metrics(model_err - base_err, episodes, horizons, steps),
        'baseline_only_segments': sorted({str(segment) for segment, _ in base_index.keys() - model_index.keys()}),
        'stage2_only_segments': sorted({str(segment) for segment, _ in model_index.keys() - base_index.keys()}),
    }


def evaluate(repo, baseline, checkpoint, splits, segments, out, device):
    setup_repo(repo)
    from memorymaze_lewm.evaluate import read_latents, run_probe
    from memorymaze_lewm.rollout import extract

    members = {split: {Path(path).resolve() for path in paths}
               for split, paths in read_json(splits)['splits'].items()}
    for record in read_json(segments)['segments']:
        if record['review_status'] != 'approved':
            continue
        path = Path(record['path']).resolve()
        if path not in members.get(record['split'], set()) or not path.is_file():
            raise ValueError(f'Invalid approved position segment path: {path} ({record["split"]}).')

    out.mkdir(parents=True, exist_ok=False)
    predictions, metrics, coverage = {}, {}, {}
    for name, path in (('baseline', baseline), ('stage2', checkpoint)):
        arm = out / name
        provenance = extract(path, segments, arm / 'latents', device=device,
                             factory=f'lewm_memory.position_eval:{name}_adapter')
        coverage[name] = {key: provenance[key] for key in ('attempted_segments', 'successful_segments', 'failures')}
        metrics[name] = run_probe(arm / 'latents', arm / 'probe')
        predictions[name] = read_latents(arm / 'probe' / 'predictions.npz')

    steps = metrics['baseline']['horizons']
    if steps != metrics['stage2']['horizons']:
        raise ValueError('The models have different rollout horizons.')
    for model in metrics.values():
        if model['probe_input_dimension'] != 192:
            raise ValueError('Expected 192-dimensional predictor latents for both models.')
    paired = paired_metrics(predictions['baseline'], predictions['stage2'], steps)
    with (out / 'comparison.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['horizon', 'b_seed42_l2', 'stage2_l2', 'stage2_minus_b_l2', 'paired_segments',
                         'b_train_mean_l2', 'b_step_mean_l2', 'stage2_train_mean_l2', 'stage2_step_mean_l2'])
        for step in steps:
            key = str(step)
            values = [paired[name][key]['mean_l2'] for name in ('baseline', 'stage2', 'stage2_minus_baseline')]
            writer.writerow([step, *values, paired['baseline'][key]['segments'],
                             *[metrics[name][reference][key]['mean_l2']
                               for name in ('baseline', 'stage2')
                               for reference in ('constant_reference', 'step_mean_reference')]])
            if step in (0, 3, 5, 10, 20, 50):
                print(f'h{step}  B seed 42={values[0]:.3f}  Stage 2={values[1]:.3f}  Delta={values[2]:+.3f}',
                      flush=True)
    write_json(out / 'comparison.json', {'coordinate_units': 'Memory Maze grid cells', 'probe_input': 'pred',
                                        'coverage': coverage, 'paired_test': paired})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('repo', 'baseline', 'checkpoint', 'splits', 'segments', 'out'):
        parser.add_argument(f'--{argument}', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    evaluate(**vars(parser.parse_args()))
