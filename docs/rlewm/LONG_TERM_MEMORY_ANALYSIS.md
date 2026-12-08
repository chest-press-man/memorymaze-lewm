# R-LeWM Long-Term Memory Analysis

## Objective

Investigate whether recurrent memory, ego-motion supervision,
and multi-step prediction improve long-term spatial memory.

## Model Variants

- R-LeWM
- Belief-based R-LeWM
- R-LeWM with motion loss
- R-LeWM with 1-step, 10-step, and 20-step prediction
- LeWM with multi-step prediction

## Final Experimental Model

GRU-based belief state + motion loss + 10-step prediction.

## Seen/Masked Evaluation

The evaluation uses 693 probe training segments,
226 validation segments, and 444 test segments.

Both conditions receive identical action sequences.
The masked condition removes the target object's red pixels
from the observed RGB frames.

### H50 Future Position Prediction

| Model | Seen L2 | Masked L2 |
|---|---:|---:|
| LeWM | 4.1582 | 4.2426 |
| R-LeWM | 3.1950 | 3.1903 |

### H50 Latent Distribution

| Metric | LeWM | R-LeWM |
|---|---:|---:|
| Variance retention | 40.25% | 0.83% |
| Paired RMS | 0.397458 | 0.003696 |
| Cosine similarity | 0.751864 | 0.999608 |

## Initial Position Recovery at H50

| Model | Linear L2 | RBF L2 |
|---|---:|---:|
| Constant | 0.9988 | 0.9988 |
| LeWM | 1.0059 | 1.0052 |
| R-LeWM latent | 0.9985 | 0.9946 |
| R-LeWM hidden | 1.0007 | 1.0022 |
| Action-only | 0.9087 | 0.9090 |

## Future Position Recovery at H50

| Model | Linear L2 | RBF L2 |
|---|---:|---:|
| Constant | 4.5154 | 4.5154 |
| LeWM | 4.1582 | 4.1693 |
| R-LeWM latent | 3.1950 | 3.1422 |
| R-LeWM hidden | 2.9768 | 2.8547 |
| Action-only | 4.0737 | 3.9524 |

## Findings

- Improved future position prediction does not necessarily
  demonstrate improved long-term visual memory.
- Both models fail to meaningfully recover the initial
  target position at H50 using the evaluated probes.
- Representation contraction alone is insufficient
  to establish visual memory degradation.
- Nonlinear probing does not recover initial position memory.
- R-LeWM outperforms the evaluated action-only probes
  in future position prediction.
- The role of ego-motion supervision and dataset shortcuts
  requires further controlled experiments.

## Evaluation Scripts

- diagnose_seen_masked_hidden.py
- diagnose_lewm_seen_masked.py
- diagnose_initial_memory.py
- plot_rollout_distribution.py
- evaluate_observed_prefix.py
- prepare_clear_sighting_segments.py

## Limitations

The causal relationship between latent contraction and memory
loss has not been established.

LeWM and R-LeWM differ in their observation history processing.
The action-only probes are not capacity-matched recurrent models.

This evaluation is separate from the team's common experience
classification probe.

## Future Work

- Oracle ego-motion evaluation
- Cumulative displacement and rotation probes
- Action shortcut analysis
- Counterfactual object location experiments
- No-op memory retention experiments
- Persistent visual memory and dynamic state separation

## Artifact Management

Model checkpoints, trained probes, and raw evaluation results
are distributed separately through GitHub Releases.
