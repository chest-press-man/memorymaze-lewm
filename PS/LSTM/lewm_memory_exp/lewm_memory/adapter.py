"""Adapters that satisfy the team contract:
    initial_latent(initial_images) -> [D]
    rollout(initial_images, past_actions, future_actions) -> [T, D]
Only the 3 initial RGB frames and recorded actions reach the model.

Use with the team CLI:  --factory lewm_memory.adapter:build_adapter
(the view is taken from the checkpoint, or from the LEWM_MEMORY_VIEW environment variable)."""
from __future__ import annotations

import hashlib
import os

import numpy as np
import torch

from .common import build_base_model
from .memory import HISTORY, VIEWS, MemoryWorldModel, build_memory, make_view, pool_patch_frames

FORMAT = 'lewm_memory_v1'


def pack_checkpoint(wm, model_config, run_cfg, stats, mem_kind, mem_cfg, latent_norm, default_view, meta):
    return {'format': FORMAT,
            'model': {k: v.detach().cpu() for k, v in wm.base.state_dict().items()},
            'model_config': model_config, 'config': dict(run_cfg), 'action_stats': stats,
            'memory': {'kind': mem_kind, 'cfg': dict(mem_cfg), 'inject': bool(wm.inject),
                       'initial_feature': wm.initial_feature,
                       'state': ({k: v.detach().cpu() for k, v in wm.mem.state_dict().items()} if wm.mem is not None else {})},
            'latent_norm': latent_norm, 'default_view': default_view, 'meta': meta}


def unpack_checkpoint(ckpt, device):
    """-> (MemoryWorldModel in eval mode, run_cfg, action_stats)."""
    if ckpt.get('format') != FORMAT:
        raise ValueError('Not a lewm_memory checkpoint')
    base, _ = build_base_model(ckpt['model_config'], ckpt['model'])
    latent_dim = int(np.asarray(ckpt['latent_norm']['mean']).shape[0])
    mem = build_memory(ckpt['memory']['kind'], latent_dim, ckpt['memory']['cfg'])
    if mem is not None:
        mem.load_state_dict(ckpt['memory']['state'], strict=True)
    wm = MemoryWorldModel(base, mem, ckpt['memory']['inject'],
                          ckpt['memory'].get('initial_feature', 'cls')).to(device).eval()
    return wm, ckpt['config'], ckpt['action_stats']


class _Base:
    """Shared preprocessing; subclasses implement _rows(z_init or pixels, acts) -> (steps+1, D) numpy."""

    def __init__(self, model, config, stats, device):
        from memorymaze_lewm.data import normalize_action, preprocess
        self.model = model.eval()
        self.config, self.stats, self.device = config, stats, device
        self._preprocess, self._normalize = preprocess, normalize_action
        self._key, self._cached = None, None

    def reset_episode(self):
        self._key, self._cached = None, None

    def _pixels(self, images):
        images = np.asarray(images)
        if images.shape[0] != HISTORY:
            raise ValueError('Invalid initial history')
        return self._preprocess(images, self.config['image_size']).unsqueeze(0).to(self.device)

    def _encoded(self, images):
        key = hashlib.sha1(np.ascontiguousarray(images).tobytes()).hexdigest()
        if key != self._key:
            self._key, self._cached = key, self._encode(self._pixels(images))
        return self._cached

    def _actions(self, past_actions, future_actions):
        past_actions, future_actions = np.asarray(past_actions), np.asarray(future_actions)
        if past_actions.shape != (HISTORY - 1, 6):
            raise ValueError('Invalid initial history')
        if future_actions.ndim != 2 or future_actions.shape[1] != 6 or len(future_actions) == 0:
            raise ValueError('Invalid future actions')
        acts = np.concatenate([past_actions, future_actions])
        return torch.from_numpy(self._normalize(acts, self.stats)).unsqueeze(0).to(self.device)


class MemoryAdapter(_Base):
    def __init__(self, wm, config, stats, device, view='concat'):
        super().__init__(wm, config, stats, device)
        if view not in VIEWS:
            raise ValueError(f'view must be one of {VIEWS}')
        self.view = view if wm.mem is not None else 'pred'

    def _encode(self, pixels):
        latents = self.model.encode_frames(pixels)
        memory_init = None
        if self.model.initial_feature == 'patchmax':
            memory_init = pool_patch_frames(self.model.base, pixels, 'patchmax').to(latents)
        return latents, memory_init

    @torch.inference_mode()
    def initial_latent(self, initial_images):
        z_init, memory_init = self._encoded(initial_images)
        mem0 = None
        if self.model.mem is not None:
            seed = self.model.memory_seed(z_init, memory_init)
            mem0 = self.model.mem.read(self.model.ingest(seed)).unsqueeze(1)
        empty = z_init.new_zeros(1, 0, z_init.shape[-1])
        return make_view(z_init[:, -1], empty, mem0, self.view)[0, 0].float().cpu().numpy()

    @torch.inference_mode()
    def rollout(self, initial_images, past_actions, future_actions):
        z_init, memory_init = self._encoded(initial_images)
        acts = self._actions(past_actions, future_actions)
        pred, mem = self.model.rollout_latents(z_init, acts, len(future_actions), memory_init)
        return make_view(z_init[:, -1], pred, mem, self.view)[0, 1:].float().cpu().numpy()


class ConstantAdapter(_Base):
    """Reference arms: the same feature of the 3 observed frames is returned at every horizon.
    feature='copy3'     : concat of the 3 observed projected latents  (plain storage; ceiling for latent memory)
    feature='patchmean' : concat of mean-pooled encoder patch tokens  (diagnostic)
    feature='patchmax'  : concat of max-pooled encoder patch tokens   (diagnostic)"""

    def __init__(self, base, config, stats, device, feature):
        super().__init__(base, config, stats, device)
        if feature not in ('copy3', 'patchmean', 'patchmax'):
            raise ValueError(feature)
        self.feature = feature

    def _encode(self, pixels):
        if self.feature == 'copy3':
            return self.model.encode({'pixels': pixels})['emb'].flatten(1)
        return pool_patch_frames(self.model, pixels, self.feature).flatten(1)

    @torch.inference_mode()
    def initial_latent(self, initial_images):
        return self._encoded(initial_images)[0].float().cpu().numpy()

    @torch.inference_mode()
    def rollout(self, initial_images, past_actions, future_actions):
        self._actions(past_actions, future_actions)  # same input validation as the real model
        row = self._encoded(initial_images)[0].float().cpu().numpy()
        return np.repeat(row[None], len(future_actions), axis=0)


def build_adapter(checkpoint, device='cpu'):
    """Team factory entry point. `checkpoint` is the loaded dict (team load_adapter) or a path."""
    if not isinstance(checkpoint, dict):
        checkpoint = torch.load(checkpoint, map_location='cpu', weights_only=False)
    wm, config, stats = unpack_checkpoint(checkpoint, device)
    view = os.environ.get('LEWM_MEMORY_VIEW') or checkpoint.get('default_view', 'concat')
    return MemoryAdapter(wm, config, stats, device, view)
