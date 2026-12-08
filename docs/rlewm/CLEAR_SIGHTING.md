Memory Maze: clear-sighting probe package
========================================
Install all three .py files in the root of ~/workspace/memorymaze-lewm.
Requires existing evaluate_observed_prefix.py, rlewm_belief_10step and previous checkpoint.

1. CPU: Compare three visibility thresholds and save contact sheets
   python -m prepare_clear_sighting_segments

Outputs:
   data/clear_sighting_v1/threshold_12.json
   data/clear_sighting_v1/threshold_30.json
   data/clear_sighting_v1/threshold_50.json
   data/clear_sighting_v1/review_XX/*.png

2. Inspect images and data counts FIRST; choose threshold on TRAIN/VAL data, not Test L2.

3. GPU: train single pooled Ridge probe (H0, H10, H20, H30, H50)
   python -m evaluate_clear_sighting_probe --segments data/clear_sighting_v1/threshold_30.json --out runs/ego_clear_sighting_t30_v1

4. For officially downloaded 9x9 NPZ files, first inspect without merging into splits:
   python -m audit_memorymaze_extra --new-dir data/external_9x9

Cautions:
- Red pixels are heuristic, not authoritative visibility.
- Eligible episodes are more important than number of correlated segments.
- New official NPZ files do NOT automatically enter current splits; do not change splits until checking model train/validation or pretraining contamination and normalizer compatibility.
- Never select a clear-pixel threshold using Test prediction errors.
