"""Teacher-forced one-step recurrent belief training (no position labels)."""
import torch


def recurrent_predictions(model, embeddings, action_embeddings):
    """embeddings [B,T+1,192], actions [B,T,192] -> predictions [B,T,192].

    Training uses real z_t at each step; evaluation uses autoregressive predictions.
    """
    batch_size, num_frames, _ = embeddings.shape
    if action_embeddings.shape[:2] != (batch_size, num_frames - 1):
        raise ValueError('Action/latent time dimensions mismatch')
    hidden = model.initial_memory(batch_size, embeddings.device, embeddings.dtype)
    predictions = []
    for t in range(num_frames - 1):
        prediction, hidden = model.predict_with_belief(
            embeddings[:, t], action_embeddings[:, t], hidden
        )
        predictions.append(prediction)
    return torch.stack(predictions, dim=1)


def loss_values(model, pixels, actions, regularizer, weight):
    output = model.encode({'pixels': pixels, 'action': actions})
    embeddings, action_embeddings = output['emb'], output['act_emb']
    predictions = recurrent_predictions(model, embeddings, action_embeddings)
    targets = embeddings[:, 1:]
    if predictions.shape != targets.shape:
        raise ValueError('Prediction and target shapes mismatch')
    mse = (predictions - targets).square().mean()
    reg = regularizer(embeddings.transpose(0, 1).float())
    total = mse + weight * reg
    latent_std = embeddings.detach().std(dim=(0, 1)).mean()
    return total, mse, reg, latent_std
