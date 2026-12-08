import hashlib
import numpy as np

from memorymaze_lewm.data import cached_episode
from memorymaze_lewm.io import read_json
from rlewm_belief_10step.adapter import (
    build_adapter as build_original_adapter,
)


SPLITS = "runs/rlewm_belief_motion_10step/splits.json"


def reference_images():
    record = read_json(SPLITS)
    paths = record["splits"]["model_train"]

    if not paths:
        raise ValueError("No model training episodes")

    episode = cached_episode(paths[0])
    images = np.asarray(episode["image"][:3]).copy()

    if images.shape[0] != 3:
        raise ValueError("Expected three reference frames")

    print(
        "Visual-fixed reference:",
        paths[0],
        "shape:", images.shape,
        "sha256:", hashlib.sha256(images.tobytes()).hexdigest(),
        flush=True,
    )

    return images


class VisualFixedAdapter:
    def __init__(self, base_adapter, images):
        self.base_adapter = base_adapter
        self.images = images
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.base_adapter, name)

    def fixed_images(self, original):
        original = np.asarray(original)

        if original.shape != self.images.shape:
            raise ValueError(
                f"Image shape mismatch: "
                f"{original.shape} vs {self.images.shape}"
            )

        return self.images.copy()

    def initial_latent(self, initial_images):
        return self.base_adapter.initial_latent(
            self.fixed_images(initial_images)
        )

    def rollout(
        self,
        initial_images,
        past_actions,
        future_actions,
    ):
        self.calls += 1

        # Only RGB is replaced.
        # Past and future actions remain unchanged.
        return self.base_adapter.rollout(
            self.fixed_images(initial_images),
            past_actions,
            future_actions,
        )


def build_adapter(checkpoint, device):
    base = build_original_adapter(checkpoint, device)
    images = reference_images()
    return VisualFixedAdapter(base, images)
