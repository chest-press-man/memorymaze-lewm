"""Memory ablations for the pretrained R-LeWM checkpoint."""

import numpy as np
import torch

from memorymaze_lewm.data import preprocess, normalize_action
from rlewm.adapter import RLeWMAdapter


class AblationAdapter(RLeWMAdapter):
    mode = None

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

        if self.mode == "reset":
            # Each transition starts with zero memory.
            # Observed history is not accumulated.
            pass

        elif self.mode == "no_correction":
            # Memory is not used for prediction.
            pass

        else:
            raise ValueError(f"Unknown ablation mode: {self.mode}")

        for t in range(len(future_actions)):
            lo = t
            z = torch.stack(states[lo:], dim=1)
            a = action_embeddings[:, lo:history + t]

            if self.mode == "reset":
                # Remove recurrent history before every prediction.
                hidden = torch.zeros_like(hidden)
                prediction, _ = self.model.predict_with_memory(
                    z, a, hidden
                )

            elif self.mode == "no_correction":
                # Pure frozen LeWM predictor.
                prediction = self.model.base.predict(z, a)[:, -1]

            states.append(prediction)
            predictions.append(prediction)

        return torch.stack(predictions, dim=1)[0].cpu().numpy()


class ResetMemoryAdapter(AblationAdapter):
    mode = "reset"


class NoCorrectionAdapter(AblationAdapter):
    mode = "no_correction"
