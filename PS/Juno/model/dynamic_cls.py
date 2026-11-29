"""Juno's Dynamic CLS objective on the team LeWM's final ViT tokens."""

from copy import deepcopy
from math import sqrt

import torch
from torch.nn import functional as F


def vit_tokens(encoder, pixels):
    batch, frames = pixels.shape[:2]
    pixels = pixels.flatten(0, 1).to(next(encoder.parameters()).dtype)
    tokens = encoder(pixels, interpolate_pos_encoding=True).last_hidden_state
    return tokens.reshape(batch, frames, *tokens.shape[1:])


def motion_target(patches, temperature, epsilon):
    delta = patches.float().diff(dim=1)
    magnitude = torch.linalg.vector_norm(delta, dim=-1) / sqrt(delta.size(-1))
    relative = magnitude / magnitude.mean(dim=-1, keepdim=True).clamp_min(epsilon)
    weights = (relative / temperature).softmax(dim=-1)
    return (weights.unsqueeze(-1) * delta).sum(dim=-2), weights


def red_patch_statistics(pixels, weights, patch_size):
    """Measure weight on patches touching a red-pixel region or its neighbors."""
    mean = pixels.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = pixels.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
    red, green, blue = (pixels * std + mean).unbind(dim=2)
    mask = (red > 60 / 255) & (red > 1.8 * green) & (red > 1.8 * blue)
    regions = F.max_pool2d(mask.flatten(0, 1)[:, None].float(), patch_size, patch_size)
    regions = F.max_pool2d(regions, 3, stride=1, padding=1).reshape(*mask.shape[:2], -1).bool()
    regions = regions[:, :-1] | regions[:, 1:]
    found = regions.any(dim=-1)
    if regions.shape != weights.shape:
        raise ValueError("Red-pixel regions do not match the encoder's patch grid")
    return (
        int(found.sum()),
        float((weights * regions).sum()),
        float(regions.float().mean(dim=-1).sum()),
    )


class DynamicCLS:
    def __init__(self, encoder, temperature, epsilon):
        self.teacher = deepcopy(encoder).eval().requires_grad_(False)
        self.temperature = temperature
        self.epsilon = epsilon

    def loss(self, model, pixels, actions, regularizer, sigreg_weight, dynamic_weight):
        tokens = vit_tokens(model.encoder, pixels)
        cls = tokens[:, :, 0]
        emb = model.projector(cls.flatten(0, 1)).reshape(*cls.shape[:2], -1)
        prediction = model.predict(emb[:, :-1], model.action_encoder(actions))
        mse = (prediction - emb[:, 1:]).square().mean()
        reg = regularizer(emb.transpose(0, 1).float())
        target, _ = self.targets(pixels)
        dynamic = (cls.float().diff(dim=1) - target).square().sum(dim=-1).mean()
        return mse + sigreg_weight * reg + dynamic_weight * dynamic, mse, reg, dynamic

    @torch.no_grad()
    def targets(self, pixels):
        patches = vit_tokens(self.teacher, pixels)[:, :, 1:]
        return motion_target(patches, self.temperature, self.epsilon)
