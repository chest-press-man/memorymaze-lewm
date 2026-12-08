# Belief State v1: 5-step autoregressive training

- This bundle adds **three files** to `rlewm_belief/`; it does not replace the existing trainer.
- Same frozen base encoder/action encoder, same GRU 1024D and latent head.
- A window has 8 image frames and 7 actions. Initial 3 frames are observed. During steps 3..7, the input is the previous *predicted* latent, never ground-truth future latent.
- The loss is the mean 5-step latent MSE. SIGReg is reported as in the original trainer; since base is frozen its gradient does not train anything.
- Set `history=7` in a copy of `configs/rlewm_belief32.json`; leave other settings (including updates) unchanged. This intentionally changes sampled temporal window length, so compare carefully and use a matched-objective baseline if claiming causal improvements.
- Use `--init-checkpoint runs/rlewm_32frame_full_001/checkpoints/best.pt` (same base as earlier) NOT a trained Belief checkpoint, because the original trainer initializes a fresh GRU and readout.
- Output `--run-dir runs/rlewm_belief_ms5_001` must be empty/new.
- The run produces standard `best.pt` compatible with `rlewm_belief.adapter:build_adapter`.
- Existing checkpoint ranking uses validation 5-step MSE, not the 50-step spatial probe metric.
