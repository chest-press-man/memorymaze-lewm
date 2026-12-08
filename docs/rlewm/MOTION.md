# Belief Multi5 + cumulative ego-motion auxiliary loss

Independent experiment. Does **not** overwrite `train_multistep.py`, `trainer_multistep.py`, `model.py` or `adapter.py`.

Training window of 8 frames; 3 real observed, 5 auto-regressive predicted. Images `image[start:start+8]`, actions `action[start+1:start+8]`, position and direction `agent_pos[start:start+8]`, `agent_dir[start:start+8]`. Agent pose labels are **never input to the predictor**, only supervision.

After recurrent transition ending at future frame `2+k` (`k=1..5`), MotionHead reads the *same* GRU hidden state that produces the predicted latent. Target is cumulative world-frame displacement `agent_pos[2+k]-agent_pos[2]` and `(sin Δθ, cos Δθ)` computed from unit direction vectors. Position and direction losses are mean squared elementwise error, separately logged. `motion_weight=0.1` and `motion_direction_weight=1.0` are starting values, **not validated optimums**.

`total = latent_5step_mse + sigreg_weight*SIGReg(frozen_real_embeddings) + motion_weight*(position_mse + motion_direction_weight*direction_mse)`.

SIGReg term is inherited from original Belief Multi5, computed on frozen real embeddings, so it adds a constant with no GRU gradients. **Do not** use predicted-latent SIGReg in this ablation.

`checkpoint['model']` stays the original BeliefLeWM state dict; `checkpoint['motion_head']` stores the auxiliary head separately. Existing `rlewm_belief.adapter:build_adapter` and same rollout/probe protocol work unchanged. Checkpoint selection is by validation latent MSE, just like baseline; inspect val motion errors too.

## Verify environment and code (repository root)

```bash
python -m py_compile rlewm_belief/model.py rlewm_belief/adapter.py rlewm_belief/train_motion.py rlewm_belief/trainer_motion.py rlewm_belief/run_train_motion.py
```

## Create config, preserving baseline settings

```bash
python - <<'PY'
import json
src='configs/rlewm_belief_ms5.json'
dst='configs/rlewm_belief_motion01.json'
with open(src) as f: cfg=json.load(f)
cfg['motion_weight']=0.1
cfg['motion_direction_weight']=1.0
cfg['purpose']='belief_multi5_cumulative_egomotion_01'
with open(dst,'w') as f: json.dump(cfg,f,indent=2)
print(dst)
PY
```

## 2-update GPU smoke test

```bash
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-00:30:00 \
  env PYTHONPATH="$PWD" bash scripts/cluster_run.sh \
  -m rlewm_belief.run_train_motion \
  --config configs/rlewm_belief_motion01.json \
  --splits runs/rlewm_32frame_full_001/splits.json \
  --run-dir runs/rlewm_belief_motion_smoke \
  --init-checkpoint runs/rlewm_32frame_full_001/checkpoints/best.pt \
  --stop-after 2
```

Check `prediction_mse`, `motion_loss`, `motion_pos_loss`, `motion_dir_loss`, `validation_motion_loss`, finite gradients, unchanged base. Under a 2-update smoke test, `best.pt` selection can differ from training completion; the `last.pt` and `best.pt` are saved at validation.

## Full 10k update

```bash
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-06:00:00 \
  env PYTHONPATH="$PWD" bash scripts/cluster_run.sh \
  -m rlewm_belief.run_train_motion \
  --config configs/rlewm_belief_motion01.json \
  --splits runs/rlewm_32frame_full_001/splits.json \
  --run-dir runs/rlewm_belief_motion_01 \
  --init-checkpoint runs/rlewm_32frame_full_001/checkpoints/best.pt
```

## Evaluation (after training)

```bash
jobsubmit -p 4000ada -c 3 -m 20G -G 1 -t 0-02:00:00 \
  env PYTHONPATH="$PWD" bash scripts/cluster_run.sh \
  -m memorymaze_lewm rollout \
  --checkpoint runs/rlewm_belief_motion_01/checkpoints/best.pt \
  --segments data/rlewm_probe_segments.json \
  --out runs/rlewm_belief_motion_01_rollout \
  --factory rlewm_belief.adapter:build_adapter \
  --device cuda --max-step 50
jobsubmit -c 3 -m 8G -G 0 -t 0-00:30:00 \
  env PYTHONPATH="$PWD" bash scripts/cluster_run.sh \
  -m memorymaze_lewm probe \
  --latents runs/rlewm_belief_motion_01_rollout \
  --out runs/rlewm_belief_motion_01_probe
```

Important caveat: helping predict **ego-motion** is not a demonstration of object memory; compare 50-step ball-relative-position L2 to Belief Multi5, and validate that Motion Head actually learns (e.g., against zero-motion baseline). Training horizon is still five steps while test horizon is 50.
