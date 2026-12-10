import copy
import torch
from torch import nn
from memorymaze_lewm.spatial_dense import SpatialDenseLeWM

class PatchLeWM(SpatialDenseLeWM):
    def __init__(self, base, options):
        super().__init__(base, options)
        width=self.encoder.config.hidden_size
        self.patch_fusion=nn.Linear(16*width,width,bias=False)
        nn.init.zeros_(self.patch_fusion.weight)

    def encode(self, info):
        pixels=info['pixels']; b,t=pixels.shape[:2]
        tokens=self.encoder(pixels.flatten(0,1).to(next(self.encoder.parameters()).dtype),interpolate_pos_encoding=True).last_hidden_state
        patch=tokens[:,1:]; n=patch.shape[1]; side=int(n**.5)
        if side*side!=n or side%4: raise ValueError('Expected square patch grid divisible by four')
        regions=patch.reshape(b*t,4,side//4,4,side//4,-1).mean((2,4)).flatten(1)
        info['emb']=self.projector(tokens[:,0]+self.patch_fusion(regions)).reshape(b,t,-1)
        if 'action' in info: info['act_emb']=self.action_encoder(info['action'])
        return info

    def inference_state(self, config):
        state,config=super().inference_state(config)
        config['_model_factory']='rlewm_dense_memory.model:build_base'
        return state,config

def build_base(config):
    from memorymaze_lewm.model import create_model
    cfg=copy.deepcopy(config); cfg.pop('_model_factory',None)
    options=cfg.pop('spatial_dense',{})
    return PatchLeWM(create_model(cfg),options)
