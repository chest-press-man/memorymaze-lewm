"""Adapter for evaluating R-LeWM with the existing LeWM Probe pipeline."""

import numpy as np
import torch

from memorymaze_lewm.data import preprocess, normalize_action
from rlewm.model import build_model


class RLeWMAdapter:
    def __init__(self, checkpoint, device):
        self.device = torch.device(device)
        self.config = checkpoint["config"]
        self.stats = checkpoint["action_stats"]

        self.model = build_model(checkpoint["model_config"])
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.to(self.device).eval()

        # Match the baseline's three-frame observation protocol.
        self.history = self.model.base.predictor.num_frames

    def reset_episode(self):
        self.hidden = None

    @torch.inference_mode()
    def initial_latent(self, initial_images):
        self.reset_episode()

        if len(initial_images) != self.history:
            raise ValueError("Invalid initial history")

        pixels = preprocess(
            initial_images, self.config["image_size"]
        ).unsqueeze(0).to(self.device)

        embeddings = self.model.encode({"pixels": pixels})["emb"]
        return embeddings[0, -1].cpu().numpy()

    @torch.inference_mode()
    def rollout(self, initial_images, past_actions, future_actions):
        self.reset_episode()

        history = self.history

        if len(initial_images) != history:
            raise ValueError("Invalid initial history")

        if past_actions.shape != (history - 1, 6):
            raise ValueError("Invalid past actions")

        if (
            future_actions.ndim != 2
            or future_actions.shape[1] != 6
            or len(future_actions) == 0
        ):
            raise ValueError("Invalid future actions")

        pixels = preprocess(
            initial_images, self.config["image_size"]
        ).unsqueeze(0).to(self.device)

        embeddings = self.model.encode({"pixels": pixels})["emb"]

        actions = np.concatenate(
            [past_actions, future_actions], axis=0
        )

        actions = torch.from_numpy(
            normalize_action(actions, self.stats)
        ).unsqueeze(0).to(self.device)

        action_embeddings = self.model.action_encoder(actions)

        states = list(embeddings.unbind(dim=1))
        predictions = []

        hidden = self.model.initial_memory(
            batch_size=1,
            device=embeddings.device,
            dtype=embeddings.dtype,
        )

        # Build memory from the observed history.
        for t in range(history - 1):
            hidden = self.model.memory_step(
                embeddings[:, t],
                action_embeddings[:, t],
                hidden,
            )

        # Blind rollout: no future RGB is provided.
        for t in range(len(future_actions)):
            lo = t

            z = torch.stack(states[lo:], dim=1)
            a = action_embeddings[:, lo:history + t]

            prediction, hidden = self.model.predict_with_memory(
                z, a, hidden
            )

            states.append(prediction)
            predictions.append(prediction)

        self.hidden = hidden

        return torch.stack(
            predictions, dim=1
        )[0].cpu().numpy()
