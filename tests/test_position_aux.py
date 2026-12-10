"""New position-label path tests. They require no data download."""
from pathlib import Path
import json

import numpy as np
import pytest
import torch
from torch import nn

from memorymaze_lewm.position_aux import DenseBPositionLeWM
from memorymaze_lewm.train import loss_values,make_batch


def position_stub():
    stub=nn.Module()
    stub.position_head=nn.Linear(192,2)
    with torch.no_grad():
        stub.position_head.weight.fill_(.02)
        stub.position_head.bias.zero_()
    stub.position_weight=.01
    stub.position_scale=10.
    return stub


def test_position_loss_gradient_correct_units_and_shape():
    obj=position_stub()
    pred=torch.randn(2,3,192,requires_grad=True)
    target=torch.arange(12,dtype=torch.float32).reshape(2,3,2)
    loss=DenseBPositionLeWM.position_auxiliary_loss(obj,pred,target)
    expected=.01*nn.functional.smooth_l1_loss(obj.position_head(pred),target/10.)
    torch.testing.assert_close(loss,expected)
    loss.backward()
    assert pred.grad.abs().sum()>0
    assert obj.position_head.weight.grad.abs().sum()>0
    with pytest.raises(ValueError):DenseBPositionLeWM.position_auxiliary_loss(obj,pred,target[:,:2])


def test_position_configuration_validates_explicit_values():
    obj=position_stub()
    DenseBPositionLeWM.configure_position_auxiliary(obj,{'weight':.01,'scale':10})
    assert obj.position_weight==.01
    with pytest.raises(ValueError):DenseBPositionLeWM.configure_position_auxiliary(obj,None)
    with pytest.raises(ValueError):DenseBPositionLeWM.configure_position_auxiliary(obj,{'weight':-1,'scale':10})


def test_train_loss_adds_position_on_shifted_predictions_not_observed_step():
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.w=nn.Parameter(torch.tensor(1.))
            self.received=None
        def encode(self,info):
            return {'emb':torch.arange(4.,device=self.w.device).reshape(1,4,1).expand(2,-1,-1)*self.w,
                    'act_emb':info['action']}
        def predict(self,emb,actions):return emb+1
        def position_auxiliary_loss(self,pred,target):
            self.received=(pred.detach().clone(),target.detach().clone())
            return pred.sum()*0+target.mean()
    class ZeroReg(nn.Module):
        def forward(self,x):return x.new_zeros(())
    model=Tiny()
    pixels=torch.zeros(2,4,3,8,8)
    acts=torch.zeros(2,3,6)
    labels=torch.tensor([[[1.,2.],[3.,4.],[5.,6.],[7.,8.]]]*2)
    result=loss_values(model,pixels,acts,ZeroReg(),0.,positions=labels)
    torch.testing.assert_close(model.received[1],labels[:,1:])
    assert result[0].item()==labels[:,1:].mean().item()
    with pytest.raises(ValueError):loss_values(model,pixels,acts,ZeroReg(),0.,positions=labels[:,:3])


def test_batch_labels_align_with_window(monkeypatch):
    from memorymaze_lewm import train as trainer
    monkeypatch.setattr(trainer,'cached_episode',lambda p:{
        'image':np.zeros((8,64,64,3),dtype=np.uint8),
        'action':np.zeros((8,6),dtype=np.float32),
        'targets_vec':np.tile(np.arange(8,dtype=np.float32)[:,None,None],(1,3,2)),
        'target_color':np.zeros((8,3)),
        'targets_pos':np.zeros((8,3,2)),
        'target_pos':np.zeros((8,2)),
    })
    monkeypatch.setattr(trainer,'make_window',lambda d,start:(d['image'][start:start+4],d['action'][start+1:start+4]))
    monkeypatch.setattr(trainer,'preprocess',lambda imgs,size:torch.zeros((4,3,size,size)))
    batch=make_batch(['fake'],np.random.default_rng(2),2,{'mean':[0]*6,'std':[1]*6},8,with_positions=True)
    assert len(batch)==3 and batch[2].shape==(2,4,2)
    assert all(torch.equal((v[:,0]-v[0,0]),torch.arange(4,dtype=torch.float32)) for v in batch[2])
    assert len(make_batch(['fake'],np.random.default_rng(2),2,{'mean':[0]*6,'std':[1]*6},8))==2


def test_unchanged_dense_b_configuration_except_explicit_new_task():
    project=Path(__file__).resolve().parents[1]
    a=json.loads((project/'configs/spatial_b.json').read_text())
    b=json.loads((project/'configs/position_b.json').read_text())
    b.pop('position_aux')
    b.pop('purpose')
    a.pop('purpose')
    assert a==b


def test_export_head_is_removed_at_state_boundary():
    # Exercise the new filtering without building a ViT (separate integrated test uses it).
    from memorymaze_lewm.spatial_dense import SpatialDenseLeWM
    obj=DenseBPositionLeWM.__new__(DenseBPositionLeWM)
    nn.Module.__init__(obj)
    def old_export(self,config):
        return {'encoder.x':torch.ones(1),'position_head.weight':torch.ones(2,192),
                'position_head.bias':torch.zeros(2)}, {'_model_factory':'memorymaze_lewm.spatial_dense:build_model'}
    original=SpatialDenseLeWM.inference_state
    SpatialDenseLeWM.inference_state=old_export
    try:
        state,cfg=DenseBPositionLeWM.inference_state(obj,{})
        assert 'encoder.x' in state
        assert not any(k.startswith('position_head.') for k in state)
    finally:
        SpatialDenseLeWM.inference_state=original
