"""Belief-state LeWM: recurrent state is the *primary* predictor input.

This is our experimental architecture, not a reproduction of a published R-LeWM M2.
"""
import copy
import torch
from torch import nn
from memorymaze_lewm.model import create_model


class BeliefLeWM(nn.Module):
    def __init__(self, base_model, hidden_dim=1024, latent_dim=192, action_dim=192):
        super().__init__()
        self.base = base_model
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.memory = nn.GRUCell(latent_dim + action_dim, hidden_dim)
        self.belief_to_latent = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 512),
            nn.GELU(),
            nn.Linear(512, latent_dim),
        )

    def encode(self, info):
        return self.base.encode(info)

    @property
    def action_encoder(self):
        return self.base.action_encoder

    def initial_memory(self, batch_size, device, dtype):
        return torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)

    def memory_step(self, latent, action_emb, hidden):
        if latent.ndim != 2 or action_emb.ndim != 2:
            raise ValueError('Expected [B,D] latent and action tensors')
        return self.memory(torch.cat((latent, action_emb), dim=-1), hidden)

    def predict_with_belief(self, latent, action_emb, hidden):
        """(z_t, a_t, b_t) -> (predicted z_{t+1}, b_{t+1})."""
        next_hidden = self.memory_step(latent, action_emb, hidden)
        next_latent = self.belief_to_latent(next_hidden)
        return next_latent, next_hidden

    def reset_episode(self):
        pass  # Belief is explicitly allocated/reset per training batch or segment.


def build_model(config):
    base_config = copy.deepcopy(config)
    base_config.pop('_belief_hidden_dim', None)
    base_config.pop('_belief_architecture', None)
    return BeliefLeWM(create_model(base_config), hidden_dim=config.get('_belief_hidden_dim', 1024))


def initialize_belief(pretrained_dir):
    """Optional fresh base initialization; checkpoint warm-start is preferred."""
    from memorymaze_lewm.model import initialize
    base, config, provenance = initialize(pretrained_dir)
    config = copy.deepcopy(config)
    config['_belief_hidden_dim'] = 1024
    config['_belief_architecture'] = 'belief_only_v1'
    return BeliefLeWM(base), config, provenance
