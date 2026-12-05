"""Memory modules and the memory-augmented rollout.

Rollout alignment is identical to memorymaze_lewm.model.LeWMAdapter.rollout:
  frames   : k = 0,1,2 are the observed initial frames, k = 3+t is predicted step t (horizon t+1)
  actions  : acts[:, k] is the action that leaves frame k (so it leads into frame k+1)
  predictor: window t uses frames t..t+2 and actions t..t+2 and outputs frame t+3
"""
from __future__ import annotations

import torch
from torch import nn

HISTORY = 3
VIEWS = ('pred', 'mem', 'concat')


class LSTMMemory(nn.Module):
    """Slow state c (constant error carousel) + gates, read out through h."""
    kind = 'lstm'

    def __init__(self, latent_dim, action_dim, mem_dim, rev_hidden, n_init=HISTORY):
        super().__init__()
        self.latent_dim, self.action_dim, self.mem_dim, self.n_init = latent_dim, action_dim, mem_dim, n_init
        self.cell = nn.LSTMCell(latent_dim + action_dim, mem_dim)
        with torch.no_grad():  # start with an open forget gate: keep by default
            self.cell.bias_ih[mem_dim:2 * mem_dim].fill_(1.0)
            self.cell.bias_hh[mem_dim:2 * mem_dim].fill_(1.0)
        self.inject = nn.Linear(mem_dim, latent_dim)
        nn.init.zeros_(self.inject.weight)
        nn.init.zeros_(self.inject.bias)  # zero start: the predictor initially behaves exactly like the baseline
        self.rev_head = nn.Sequential(nn.Linear(mem_dim, rev_hidden), nn.GELU(), nn.Linear(rev_hidden, n_init * latent_dim))

    def init_state(self, batch, device, dtype):
        zeros = torch.zeros(batch, self.mem_dim, device=device, dtype=dtype)
        return (zeros, zeros.clone())

    def step(self, latent, action, state):
        return self.cell(torch.cat([latent, action], dim=-1), state)

    def read(self, state):
        return state[0]


class EMAMemory(nn.Module):
    """Fixed-rate slow state: m <- alpha*m + (1-alpha)*latent. No learned parameters (fast/slow idea)."""
    kind = 'ema'

    def __init__(self, latent_dim, alpha):
        super().__init__()
        if not 0.0 <= alpha < 1.0:
            raise ValueError('alpha must be in [0,1)')
        self.latent_dim, self.mem_dim = latent_dim, latent_dim
        self.register_buffer('alpha', torch.tensor(float(alpha)))
        self.inject = None
        self.rev_head = None

    def init_state(self, batch, device, dtype):
        return None

    def step(self, latent, action, state):
        return latent if state is None else self.alpha * state + (1.0 - self.alpha) * latent

    def read(self, state):
        return state


def build_memory(kind, latent_dim, cfg):
    if kind == 'none':
        return None
    if kind == 'lstm':
        return LSTMMemory(latent_dim, 6, int(cfg['mem_dim']), int(cfg['rev_hidden']))
    if kind == 'ema':
        return EMAMemory(latent_dim, float(cfg['alpha']))
    raise ValueError(f'Unknown memory kind: {kind}')


class MemoryWorldModel(nn.Module):
    """Team world model (`base`) + optional memory module."""

    def __init__(self, base, mem=None, inject=False, initial_feature='cls'):
        super().__init__()
        self.base = base
        self.mem = mem
        self.inject = bool(inject and mem is not None and getattr(mem, 'inject', None) is not None)
        if initial_feature not in ('cls', 'patchmax') or (initial_feature == 'patchmax' and mem is None):
            raise ValueError(f'Unsupported memory input: {initial_feature}')
        self.initial_feature = initial_feature

    def encode_frames(self, pixels):
        """pixels (B,T,3,H,W) already preprocessed -> latents (B,T,D)."""
        return self.base.encode({'pixels': pixels})['emb']

    def ingest(self, z_init):
        """Feed the observed initial latents to the memory. Actions are not used here so that the state
        after ingestion is the same whether or not past actions are available (adapter.initial_latent)."""
        memory = self.mem
        state = memory.init_state(z_init.shape[0], z_init.device, z_init.dtype)
        zero_action = torch.zeros(z_init.shape[0], getattr(memory, 'action_dim', 6), device=z_init.device, dtype=z_init.dtype)
        for k in range(z_init.shape[1]):
            state = memory.step(z_init[:, k], zero_action, state)
        return state

    def rollout_latents(self, z_init, acts, steps, memory_init=None):
        """z_init (B,3,D); acts (B,2+steps,6) normalized.
        -> pred (B,steps,D), mem (B,steps+1,M) or None. mem[:,0] is the state right after the 3 observed
        frames; mem[:,t+1] is the state after predicted step t (horizon t+1)."""
        if z_init.shape[1] != HISTORY or acts.shape[1] != HISTORY - 1 + steps:
            raise ValueError(f'Bad rollout shapes: z_init {tuple(z_init.shape)}, acts {tuple(acts.shape)}, steps {steps}')
        act_emb = self.base.action_encoder(acts)
        states = [z_init[:, k] for k in range(HISTORY)]
        memory = self.mem
        mems = None
        if memory is not None:
            state = self.ingest(self.memory_seed(z_init, memory_init))
            mems = [memory.read(state)]
        preds = []
        for t in range(steps):
            window = torch.stack(states[t:t + HISTORY], dim=1)
            if self.inject:
                window = window + memory.inject(memory.read(state)).unsqueeze(1)
            nxt = self.base.predict(window, act_emb[:, t:t + HISTORY])[:, -1]
            states.append(nxt)
            preds.append(nxt)
            if memory is not None:  # action that led into the predicted frame
                state = memory.step(nxt, acts[:, HISTORY - 1 + t].to(nxt.dtype), state)
                mems.append(memory.read(state))
        return torch.stack(preds, dim=1), (torch.stack(mems, dim=1) if mems is not None else None)

    def memory_seed(self, z_init, memory_init):
        if self.initial_feature == 'cls':
            return z_init
        if memory_init is None or memory_init.shape != z_init.shape:
            raise ValueError('The patch memory requires one pooled token per initial frame with the latent width.')
        return memory_init


def pool_patch_frames(base, pixels, feature):
    """Pool spatial tokens per frame, preserving the batch and time axes."""
    frames = pixels.flatten(0, 1).to(next(base.encoder.parameters()).dtype)
    tokens = base.encoder(frames, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
    pooled = tokens.mean(1) if feature == 'patchmean' else tokens.amax(1)
    return pooled.reshape(*pixels.shape[:2], -1)


def make_view(z0, pred, mem, view):
    """Rows 0..steps of the latent handed to the probe. z0 (B,D) is the last observed latent."""
    full_pred = torch.cat([z0.unsqueeze(1), pred], dim=1)
    if view == 'pred' or mem is None:
        return full_pred
    if view == 'mem':
        return mem
    if view == 'concat':
        return torch.cat([full_pred, mem], dim=-1)
    raise ValueError(f'Unknown view: {view}')
