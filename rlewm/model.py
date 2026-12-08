
"""GRU-memory extension of the existing LeWM model."""

import torch
from torch import nn

from memorymaze_lewm.model import create_model


class RLeWM(nn.Module):
    def __init__(self, base_model, hidden_dim=192):
        super().__init__()

        self.base = base_model

        latent_dim = 192
        action_dim = 192

        self.memory = nn.GRUCell(
            input_size=latent_dim + action_dim,
            hidden_size=hidden_dim,
        )

        self.memory_to_latent = nn.Linear(hidden_dim, latent_dim)

        # Start with zero memory correction.
        nn.init.zeros_(self.memory_to_latent.weight)
        nn.init.zeros_(self.memory_to_latent.bias)

        # NEW: Predict the current ego-relative object position
        # from the GRU hidden state.
        self.position_head = nn.Linear(hidden_dim, 2)

    def encode(self, info):
        return self.base.encode(info)

    @property
    def action_encoder(self):
        return self.base.action_encoder

    def initial_memory(self, batch_size, device, dtype):
        return torch.zeros(
            batch_size,
            self.memory.hidden_size,
            device=device,
            dtype=dtype,
        )

    def memory_step(self, latent, action_emb, hidden):
        x = torch.cat([latent, action_emb], dim=-1)
        return self.memory(x, hidden)

    def predict_position(self, hidden):
        """
        Predict ego-relative object coordinates.

        hidden:   [B, hidden_dim]
        returns:  [B, 2] (x, y)
        """
        return self.position_head(hidden)

    def predict_with_memory(self, latents, actions, hidden):
        """
        latents: [B, T, 192]
        actions: [B, T, 192]
        hidden:  [B, hidden_dim]

        returns:
            prediction: [B, 192]
            hidden:     [B, hidden_dim]
        """
        base_prediction = self.base.predict(latents, actions)

        hidden = self.memory_step(
            latents[:, -1],
            actions[:, -1],
            hidden,
        )

        correction = self.memory_to_latent(hidden)

        prediction = base_prediction[:, -1] + correction

        return prediction, hidden

    def reset_episode(self):
        # Hidden state is managed explicitly by the training/rollout code.
        pass


def build_model(config):
    """Factory compatible with the team's model configuration."""
    base_model = create_model(config)
    return RLeWM(base_model)


def initialize_rlewm(pretrained_dir):
    """Initialize R-LeWM from the same pretrained LeWM weights."""
    from memorymaze_lewm.model import initialize

    base_model, config, provenance = initialize(pretrained_dir)

    model = build_model(config)
    model.base.load_state_dict(base_model.state_dict(), strict=True)

    return model, config, provenance
