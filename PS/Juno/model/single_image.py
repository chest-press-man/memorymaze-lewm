"""One real frame at the same Step 0 origin as the team's standard evaluation."""

import torch

from memorymaze_lewm.data import normalize_action, preprocess
from memorymaze_lewm.model import LeWMAdapter, create_model


class SingleImageAdapter(LeWMAdapter):
    @torch.inference_mode()
    def initial_latent(self, initial_images):
        self.reset_episode()
        pixels = preprocess(initial_images[-1:], self.config["image_size"])
        pixels = pixels.unsqueeze(0).to(self.device)
        return self.model.encode({"pixels": pixels})["emb"][0, 0].cpu().numpy()

    @torch.inference_mode()
    def rollout(self, initial_images, past_actions, future_actions):
        self.reset_episode()
        pixels = preprocess(initial_images[-1:], self.config["image_size"]).to(self.device)
        actions = torch.from_numpy(normalize_action(future_actions, self.stats)).to(self.device)
        result = self.model.rollout(
            {"pixels": pixels[None, None]}, actions[None, None], history_size=self.config["history"]
        )
        return result["predicted_emb"][0, 0, 1:].cpu().numpy()


def build_adapter(checkpoint, device):
    model = create_model(checkpoint["model_config"])
    model.load_state_dict(checkpoint["model"], strict=True)
    return SingleImageAdapter(model.to(device), checkpoint["config"], checkpoint["action_stats"])
