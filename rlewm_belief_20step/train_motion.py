"""Five-step blind latent-rollout training, with three real observed frames.

The future encoded features are used exclusively as regression targets.
No object/position labels are consumed.
"""
import torch
from torch import nn

OBSERVED_FRAMES = 3
ROLLOUT_STEPS = 20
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
    belief_states = []
    for t in range(OBSERVED_FRAMES - 1, WINDOW_FRAMES - 1):
        current, hidden = model.predict_with_belief(current, action_embeddings[:, t], hidden)
        predictions.append(current)
        belief_states.append(hidden)
    return torch.stack(predictions, dim=1), torch.stack(belief_states, dim=1)


def loss_values(model, motion_head, pixels, actions, poses, directions, regularizer, weight, motion_weight, direction_weight, position_weight=1.0):
    """Supervise cumulative ego-motion at horizons 1..5 relative to observed frame 2.

    poses: [B,8,2] in maze-world coordinates; directions: [B,8,2] unit headings.
    Does not feed future poses or headings into the recurrent predictor.
    """
    output = model.encode({'pixels': pixels, 'action': actions})
    embeddings, action_embeddings = output['emb'], output['act_emb']
    predictions, belief_states = recurrent_predictions(model, embeddings, action_embeddings)
    targets = embeddings[:, OBSERVED_FRAMES:]
    if predictions.shape != targets.shape:
        raise ValueError(f'Prediction shape {predictions.shape} != target shape {targets.shape}')
    mse = (predictions - targets).square().mean()
    # Frozen base: SIGReg is logged for compatibility; it has no trainable gradient.
    reg = regularizer(embeddings.transpose(0, 1).float())
    # Motion targets are strictly auxiliary: no future pose or direction enters rollout.
    # Use cumulative world-frame displacement relative to the final observed frame (frame 2).
    delta_pos = poses[:, OBSERVED_FRAMES:, :] - poses[:, OBSERVED_FRAMES-1:OBSERVED_FRAMES, :]
    d0 = directions[:, OBSERVED_FRAMES-1:OBSERVED_FRAMES, :]
    dk = directions[:, OBSERVED_FRAMES:, :]
    cosine = (d0 * dk).sum(dim=-1, keepdim=True)
    sine = d0[..., 0:1] * dk[..., 1:2] - d0[..., 1:2] * dk[..., 0:1]
    motion_target = torch.cat((delta_pos, sine, cosine), dim=-1)
    motion_output = motion_head(belief_states)
    position_loss = (motion_output[..., :2] - motion_target[..., :2]).square().mean()
    direction_loss = (motion_output[..., 2:] - motion_target[..., 2:]).square().mean()
    motion_loss = position_weight * position_loss + direction_weight * direction_loss
    total = mse + weight * reg + motion_weight * motion_loss
    latent_std = embeddings.detach().std(dim=(0, 1)).mean()
    return total, mse, reg, latent_std, motion_loss, position_loss, direction_loss


class MotionHead(nn.Module):
    """Training-only readout: hidden 1024 -> cumulative dx,dy,sin(dtheta),cos(dtheta)."""
    def __init__(self, hidden_dim=1024):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden_dim, 128), nn.GELU(), nn.Linear(128, 4))

    def forward(self, belief_states):
        return self.net(belief_states)
