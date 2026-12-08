"""Five-step autoregressive Belief training with trainable predicted-latent SIGReg.

Experimental ablation: preserve the frozen image/action encoders and GRU architecture.
The 5 future ground-truth embeddings are targets only.
"""

import torch

OBSERVED_FRAMES = 3
ROLLOUT_STEPS = 5
WINDOW_FRAMES = OBSERVED_FRAMES + ROLLOUT_STEPS


def recurrent_predictions(model, embeddings, action_embeddings):
    """[B,8,D] observations -> [B,5,D] predictions for frames 3..7.

    Warm-up transitions 0->1, 1->2 use real z_0, z_1.
    At 2->3 use real z_2. Thereafter feed only predicted z_3..z_6.
    Future real z_3..z_7 are never used as recurrent inputs.
    """
    if embeddings.ndim != 3 or embeddings.shape[1] != WINDOW_FRAMES:
        raise ValueError(f'Expected [B,{WINDOW_FRAMES},D] embeddings, got {tuple(embeddings.shape)}')
    if action_embeddings.shape[:2] != (embeddings.shape[0], WINDOW_FRAMES - 1):
        raise ValueError('Action/latent time dimensions mismatch')

    hidden = model.initial_memory(embeddings.shape[0], embeddings.device, embeddings.dtype)
    for t in range(OBSERVED_FRAMES - 1):
        _, hidden = model.predict_with_belief(embeddings[:, t], action_embeddings[:, t], hidden)

    current = embeddings[:, OBSERVED_FRAMES - 1]
    predictions = []
    for t in range(OBSERVED_FRAMES - 1, WINDOW_FRAMES - 1):
        current, hidden = model.predict_with_belief(current, action_embeddings[:, t], hidden)
        predictions.append(current)
    return torch.stack(predictions, dim=1)


def loss_values(model, pixels, actions, regularizer, weight):
    output = model.encode({'pixels': pixels, 'action': actions})
    embeddings, action_embeddings = output['emb'], output['act_emb']
    predictions = recurrent_predictions(model, embeddings, action_embeddings)
    targets = embeddings[:, OBSERVED_FRAMES:]
    if predictions.shape != targets.shape:
        raise ValueError(f'Prediction shape {predictions.shape} != target shape {targets.shape}')
    mse = (predictions - targets).square().mean()
    # Crucial: regularize PREDICTED latents, not frozen-encoder targets.
    # SIGReg receives [time, batch, features], like the original LeWM code.
    reg = regularizer(predictions.transpose(0, 1).float())
    total = mse + weight * reg
    latent_std = embeddings.detach().std(dim=(0, 1)).mean()
    return total, mse, reg, latent_std
