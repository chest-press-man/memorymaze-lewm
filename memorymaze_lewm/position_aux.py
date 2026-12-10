"""Dense B + directly supervised red-ball relative position on shifted latents.

This auxiliary task is explicitly NEW supervision not used by original Dense B.
Ground truth is read ONLY from model-train NPZ, never passed to rollout.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from .spatial_dense import SpatialDenseLeWM


class DenseBPositionLeWM(SpatialDenseLeWM):
    def __init__(self,base):
        super().__init__(base,{'pooling':False,'dense':True})
        width=self.encoder.config.hidden_size
        self.position_head=nn.Linear(width,2)
        nn.init.zeros_(self.position_head.weight)
        nn.init.zeros_(self.position_head.bias)
        self.position_weight=None
        self.position_scale=None

    def configure_position_auxiliary(self,options):
        if not isinstance(options,dict) or set(options)!={'weight','scale'}:
            raise ValueError('Expected explicit position_aux config with weight and scale')
        weight=float(options['weight']);scale=float(options['scale'])
        if not 0<weight<=1 or not 0<scale<=1000:
            raise ValueError('Invalid position auxiliary weight or target scale')
        self.position_weight=weight;self.position_scale=scale

    def position_auxiliary_loss(self,pred,target):
        if self.position_weight is None or self.position_scale is None:
            raise RuntimeError('Position loss not configured')
        if pred.ndim!=3 or target.shape!=(*pred.shape[:2],2):
            raise ValueError('Predictions [B,T,D] and targets [B,T,2] must align')
        if not torch.isfinite(target).all():
            raise ValueError('Nonfinite position labels')
        return self.position_weight*F.smooth_l1_loss(
            self.position_head(pred.float()),target.float()/self.position_scale)

    def inference_state(self,config):
        # Teacher, dense patch head, position head are all training-only.
        state,export_config=super().inference_state(config)
        state={key:value for key,value in state.items() if not key.startswith('position_head.')}
        return state,export_config


def build_position_b(config):
    from .model import create_model
    clean=copy.deepcopy(config)
    clean.pop('_model_factory',None)
    if 'spatial_dense' in clean or 'position_aux' in clean:
        raise ValueError('Position B factory expects original plain LeWM model config')
    return DenseBPositionLeWM(create_model(clean))
