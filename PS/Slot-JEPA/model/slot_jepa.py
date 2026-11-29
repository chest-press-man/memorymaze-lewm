"""A fixed first-observation object token for the team LeWM."""

import torch
from torch import nn
from torch.nn import functional as F

from memorymaze_lewm.data import preprocess
from memorymaze_lewm.model import LeWMAdapter, create_model
from memorymaze_lewm.vendor.lewm import LeWM


def red_mask(first_pixels):
    """Find red pixels in the team's resized, ImageNet-normalized first frames."""
    first_pixels = first_pixels.float()
    mean = first_pixels.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = first_pixels.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    red, green, blue = (first_pixels * std + mean).unbind(dim=1)
    # Use the team's color thresholds after resize and suppress the original 2px rim.
    height, width = red.shape[-2:]
    rows = (torch.arange(height, device=red.device) + 0.5) / height
    columns = (torch.arange(width, device=red.device) + 0.5) / width
    interior = ((rows >= 2 / 64) & (rows < 62 / 64))[:, None] & (
        (columns >= 2 / 64) & (columns < 62 / 64)
    )[None, :]
    return (red > 60 / 255) & (red > 1.8 * green) & (red > 1.8 * blue) & interior


def describe_object(first_pixels, patch_features, patch_size):
    mask = red_mask(first_pixels)
    height, width = mask.shape[-2:]
    weights = F.avg_pool2d(mask[:, None].float(), patch_size, stride=patch_size).flatten(1)
    if weights.shape[1] != patch_features.shape[1]:
        raise ValueError("The color mask and ViT patch grid do not align")
    patch_mass = weights.sum(dim=1, keepdim=True)
    weights = (weights / patch_mass.clamp_min(1e-8)).to(patch_features.dtype)
    appearance = torch.bmm(weights[:, None], patch_features).squeeze(1)

    rows = (torch.arange(height, device=mask.device) + 0.5) / height
    columns = (torch.arange(width, device=mask.device) + 0.5) / width
    area = mask.sum(dim=(1, 2))
    centroid_x = (mask.sum(dim=1) * columns).sum(dim=1) / area.clamp_min(1)
    centroid_y = (mask.sum(dim=2) * rows).sum(dim=1) / area.clamp_min(1)
    geometry = torch.stack((centroid_x, centroid_y, area / (height * width)), dim=1)
    return torch.cat((appearance, geometry.to(appearance.dtype)), dim=1), patch_mass > 0


class ObjectMemoryLeWM(LeWM):
    def __init__(self, base):
        super().__init__(base.encoder, base.predictor, base.action_encoder, base.projector, base.pred_proj)
        self.patch_size = base.encoder.config.patch_size
        visual_dim = base.encoder.config.hidden_size
        action_dim = base.action_encoder.emb_dim
        with torch.random.fork_rng(devices=[]):
            self.object_projection = nn.Sequential(nn.Linear(visual_dim + 3, 64), nn.GELU())
            self.object_condition = nn.Linear(64, action_dim, bias=False)
        nn.init.zeros_(self.object_condition.weight)
        self.reset_episode()

    def reset_episode(self):
        self._object_token = None

    def encode(self, info, *, remember_object=True):
        pixels = info["pixels"].to(next(self.encoder.parameters()).dtype)
        batch, frames = pixels.shape[:2]
        features = self.encoder(pixels.flatten(0, 1), interpolate_pos_encoding=True).last_hidden_state
        info["emb"] = self.projector(features[:, 0]).reshape(batch, frames, -1)

        if remember_object:
            first_frame_patches = features[::frames, 1:]
            descriptor, found = describe_object(pixels[:, 0], first_frame_patches, self.patch_size)
            self._object_token = self.object_projection(descriptor) * found
        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])
        return info

    def predict(self, emb, act_emb):
        if self._object_token is None or self._object_token.size(0) != emb.size(0):
            raise RuntimeError("Encode the initial frames for this batch before calling predict")
        memory_condition = self.object_condition(self._object_token)[:, None]
        return super().predict(emb, act_emb + memory_condition)


def build_model(model_config):
    return ObjectMemoryLeWM(create_model(model_config))


class ObjectMemoryAdapter(LeWMAdapter):
    @torch.inference_mode()
    def initial_latent(self, initial_images):
        self.reset_episode()
        if len(initial_images) != self.config["history"]:
            raise ValueError("Invalid initial history")
        pixels = preprocess(initial_images, self.config["image_size"]).unsqueeze(0).to(self.device)
        return self.model.encode({"pixels": pixels}, remember_object=False)["emb"][0, -1].cpu().numpy()

    def rollout(self, initial_images, past_actions, future_actions):
        try:
            return super().rollout(initial_images, past_actions, future_actions)
        finally:
            self.reset_episode()


def build_adapter(checkpoint, device):
    model = create_model(checkpoint["model_config"])
    if not isinstance(model, ObjectMemoryLeWM):
        raise ValueError("Expected a Slot-JEPA object-memory checkpoint")
    model.load_state_dict(checkpoint["model"], strict=True)
    return ObjectMemoryAdapter(model.to(device), checkpoint["config"], checkpoint["action_stats"])
