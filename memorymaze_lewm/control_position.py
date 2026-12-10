"""Control (plain LeWM) + supervised red-ball relative-position auxiliary loss.

Training head only: no dense patch predictor, EMA teacher, or spatial pooling.
The head is excluded from inference; ridge probe evaluates latent representations.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from .vendor.lewm import LeWM


class ControlPositionLeWM(LeWM):
    def __init__(self, base):
        super().__init__(base.encoder, base.predictor, base.action_encoder,
                         base.projector, base.pred_proj)
        self.position_head = nn.Linear(self.encoder.config.hidden_size, 2)
        nn.init.zeros_(self.position_head.weight)
        nn.init.zeros_(self.position_head.bias)
        self.position_weight = None
        self.position_scale = None

    def configure_position_auxiliary(self, options):
        if not isinstance(options, dict) or set(options) != {'weight', 'scale'}:
            raise ValueError('Expected position_aux with exactly weight and scale')
        weight, scale = float(options['weight']), float(options['scale'])
        if not (0 < weight <= 1 and 0 < scale <= 1000):
            raise ValueError('Invalid position auxiliary weight or scale')
        self.position_weight, self.position_scale = weight, scale

    def position_auxiliary_loss(self, predicted, labels):
        if self.position_weight is None or self.position_scale is None:
            raise RuntimeError('Position auxiliary loss not configured')
        if predicted.ndim != 3 or labels.shape != (*predicted.shape[:2], 2):
            raise ValueError('Expected latent [B,3,D], position labels [B,3,2]')
        if not torch.isfinite(labels).all():
            raise ValueError('Nonfinite relative position labels')
        return self.position_weight * F.smooth_l1_loss(
            self.position_head(predicted.float()), labels.float() / self.position_scale)

    def inference_state(self, model_config):
        # A plain original LeWM with identical encoder/predictor architecture.
        config = copy.deepcopy(model_config)
        if config.get('_model_factory') != 'memorymaze_lewm.control_position:build_control_position':
            raise ValueError('Unexpected training model factory at inference export')
        config.pop('_model_factory')
        state = {k: v for k, v in self.state_dict().items()
                 if not k.startswith('position_head.')}
        return state, config


def build_control_position(model_config):
    from .model import create_model
    config = copy.deepcopy(model_config)
    config.pop('_model_factory', None)
    if 'spatial_dense' in config or 'position_aux' in config:
        raise ValueError('Control + Position requires the original plain LeWM model configuration')
    return ControlPositionLeWM(create_model(config))
