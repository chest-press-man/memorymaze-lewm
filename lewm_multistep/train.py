"""Match memorymaze_lewm.model.LeWMAdapter's rolling-history predictor calls.

First 3 frames are observed. 5 future latent predictions are fed back as
inputs; all future true latents are used ONLY as detached MSE targets.
"""
import torch

OBSERVED = 3
FUTURE = 5
WINDOW = OBSERVED + FUTURE


def predictions(model, embeddings, action_embeddings):
    if embeddings.ndim != 3 or embeddings.shape[1] != WINDOW:
        raise ValueError(f"Expected embeddings [B,{WINDOW},D], got {tuple(embeddings.shape)}")
    if action_embeddings.shape[:2] != (embeddings.shape[0], WINDOW - 1):
        raise ValueError("Expected [B,7,A] action embeddings")
    states = list(embeddings[:, :OBSERVED].unbind(1))
    output = []
    # At t=0: z_0,z_1,z_2; a_0,a_1,a_2 -> predict z_3.
    # After each call, append prediction and keep the LAST three states.
    for k in range(FUTURE):
        history = torch.stack(states[-OBSERVED:], dim=1)
        acts = action_embeddings[:, k:k + OBSERVED]
        next_latent = model.predict(history, acts)[:, -1]
        states.append(next_latent)  # NO detach; BPTT through all five steps.
        output.append(next_latent)
    return torch.stack(output, dim=1)


def loss_values(model, pixels, actions):
    # Frozen encoder/projector/action encoder are left in eval mode.
    with torch.no_grad():
        encoded = model.encode({'pixels': pixels, 'action': actions})
        z = encoded['emb']
        a = encoded['act_emb']
    pred = predictions(model, z, a)
    target = z[:, OBSERVED:].detach()
    if pred.shape != target.shape:
        raise RuntimeError(f"Prediction / target shape mismatch: {pred.shape} / {target.shape}")
    mse_by_step = (pred - target).square().mean(dim=(0, 2))
    loss = mse_by_step.mean()
    latent_std = z.float().std(dim=(0, 1)).mean().detach()
    return loss, mse_by_step.detach(), latent_std
