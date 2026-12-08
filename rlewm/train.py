
"""Training losses for recurrent LeWM."""

import torch
import torch.nn.functional as F

from memorymaze_lewm.vendor.sigreg import SIGReg


def recurrent_predictions(model, embeddings, action_embeddings):
    """
    Autoregressive recurrent predictions with teacher forcing.

    embeddings:       [B, T+1, D]
    action_embeddings: [B, T, A]

    Returns:
        predictions:   [B, T, D]
        hidden_states: [B, T, hidden_dim]
    """
    batch_size, num_frames, latent_dim = embeddings.shape

    if action_embeddings.shape[:2] != (batch_size, num_frames - 1):
        raise ValueError("Action and embedding lengths do not match")

    hidden = model.initial_memory(
        batch_size,
        embeddings.device,
        embeddings.dtype,
    )

    predictions = []
    hidden_states = []

    for t in range(num_frames - 1):
        # Keep the original LeWM context window.
        start = max(0, t + 1 - model.base.predictor.num_frames)

        z = embeddings[:, start:t + 1]
        a = action_embeddings[:, start:t + 1]

        prediction, hidden = model.predict_with_memory(
            z, a, hidden
        )

        predictions.append(prediction)
        hidden_states.append(hidden)

    return (
        torch.stack(predictions, dim=1),
        torch.stack(hidden_states, dim=1),
    )


def loss_values(
    model,
    pixels,
    actions,
    regularizer,
    weight,
    target_positions=None,
    spatial_weight=0.1,
):
    """
    Prediction MSE + SIGReg + optional Spatial Loss.

    target_positions:
        [B, T, 2]
        Ego-relative object coordinates aligned with
        the predicted next-frame positions.
    """
    output = model.encode({
        "pixels": pixels,
        "action": actions,
    })

    embeddings = output["emb"]
    action_embeddings = output["act_emb"]

    predictions, hidden_states = recurrent_predictions(
        model,
        embeddings,
        action_embeddings,
    )

    targets = embeddings[:, 1:]

    if predictions.shape != targets.shape:
        raise ValueError("Prediction and target shapes differ")

    mse = (predictions - targets).square().mean()

    reg = regularizer(
        embeddings.transpose(0, 1).float()
    )

    spatial_loss = mse.new_zeros(())

    if target_positions is not None:
        expected_shape = (
            hidden_states.shape[0],
            hidden_states.shape[1],
            2,
        )
        if target_positions.shape != expected_shape:
            raise ValueError(
                f"Expected target_positions {expected_shape}, "
                f"got {tuple(target_positions.shape)}"
            )

        predicted_positions = model.predict_position(
            hidden_states
        )

        spatial_loss = F.mse_loss(
            predicted_positions,
            target_positions.to(
                device=predicted_positions.device,
                dtype=predicted_positions.dtype,
            ),
        )

    total = mse + weight * reg + spatial_weight * spatial_loss

    latent_std = embeddings.detach().std(dim=(0, 1)).mean()

    return total, mse, reg, latent_std
