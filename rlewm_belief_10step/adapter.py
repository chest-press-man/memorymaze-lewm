"""Evaluation interface aligned with the shared Memory Maze 50-step protocol."""
import numpy as np
import torch
from memorymaze_lewm.data import normalize_action, preprocess
from .model import build_model


class BeliefAdapter:
    def __init__(self, model, config, stats):
        self.model = model.eval()
        self.config = config
        self.stats = stats
        self.device = next(model.parameters()).device

    @torch.inference_mode()
    def initial_latent(self, initial_images):
        if len(initial_images) != 3:
            raise ValueError('Requires three initial RGB frames')
        pixels = preprocess(initial_images, self.config['image_size']).unsqueeze(0).to(self.device)
        return self.model.encode({'pixels': pixels})['emb'][0, -1].cpu().numpy()

    @torch.inference_mode()
    def rollout(self, initial_images, past_actions, future_actions):
        if len(initial_images) != 3 or past_actions.shape != (2, 6):
            raise ValueError('Expected initial RGB x3, past actions [2,6]')
        if future_actions.ndim != 2 or future_actions.shape[1] != 6 or len(future_actions) < 1:
            raise ValueError('Expected future actions [H,6]')
        pixels = preprocess(initial_images, self.config['image_size']).unsqueeze(0).to(self.device)
        observed = self.model.encode({'pixels': pixels})['emb']  # [1,3,192]
        raw_actions = np.concatenate((past_actions, future_actions), axis=0)
        action_t = torch.from_numpy(normalize_action(raw_actions, self.stats)).unsqueeze(0).to(self.device)
        action_emb = self.model.action_encoder(action_t)
        hidden = self.model.initial_memory(1, observed.device, observed.dtype)
        # Two observed transitions: (z_{-2},a_{-2}), (z_{-1},a_{-1}).
        # Do not predict here: only initialize the recurrent history.
        for k in range(2):
            hidden = self.model.memory_step(observed[:, k], action_emb[:, k], hidden)
        current_latent = observed[:, -1]
        outputs = []
        for k in range(len(future_actions)):
            # a_k moves from current time to the next state.
            current_latent, hidden = self.model.predict_with_belief(
                current_latent, action_emb[:, k + 2], hidden
            )
            outputs.append(current_latent)
        return torch.stack(outputs, dim=1)[0].cpu().numpy()


def build_adapter(checkpoint, device='cpu'):
    model = build_model(checkpoint['model_config'])
    model.load_state_dict(checkpoint['model'], strict=True)
    model.to(device)
    return BeliefAdapter(model, checkpoint['config'], checkpoint['action_stats'])
