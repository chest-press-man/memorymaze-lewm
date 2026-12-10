"""Unit checks for Control+Position; no external datasets required."""
from pathlib import Path
import json

import numpy as np
import pytest
import torch
from torch import nn

from memorymaze_lewm.control_position import ControlPositionLeWM
from memorymaze_lewm.train import make_batch, loss_values


def position_stub():
    m = nn.Module()
    m.position_head = nn.Linear(192, 2)
    with torch.no_grad():
        m.position_head.weight.fill_(.02)
        m.position_head.bias.zero_()
    m.position_weight, m.position_scale = .01, 10.
    return m


def test_position_loss_gradient_and_alignment():
    m = position_stub()
    pred = torch.randn(2, 3, 192, requires_grad=True)
    labels = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    loss = ControlPositionLeWM.position_auxiliary_loss(m, pred, labels)
    expected = .01 * nn.functional.smooth_l1_loss(m.position_head(pred), labels / 10)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert pred.grad.abs().sum() > 0
    assert m.position_head.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        ControlPositionLeWM.position_auxiliary_loss(m, pred, labels[:, :2])


def test_configuration_validation():
    m = position_stub()
    ControlPositionLeWM.configure_position_auxiliary(m, {'weight':.01,'scale':10})
    assert m.position_weight == .01
    for bad in [None, {'weight':.01}, {'weight':-1,'scale':10}]:
        with pytest.raises(ValueError):
            ControlPositionLeWM.configure_position_auxiliary(m, bad)


def test_loss_supervises_future_three_not_first_frame():
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__();self.w=nn.Parameter(torch.tensor(1.));self.received=None
        def encode(self,info):
            return {'emb':torch.arange(4.).reshape(1,4,1).expand(2,-1,-1)*self.w,
                    'act_emb':info['action']}
        def predict(self,z,action):return z+1
        def position_auxiliary_loss(self,z,y):
            self.received=y.detach().clone()
            return z.sum()*0+y.mean()
    class ZeroReg(nn.Module):
        def forward(self,z):return z.new_zeros(())
    m=Tiny();x=torch.zeros(2,4,3,8,8);a=torch.zeros(2,3,6)
    labels=torch.tensor([[[1.,2.],[3.,4.],[5.,6.],[7.,8.]]]*2)
    v=loss_values(m,x,a,ZeroReg(),0.,positions=labels)
    torch.testing.assert_close(m.received,labels[:,1:])
    assert v[0].item()==labels[:,1:].mean().item()


def test_batch_position_labels(monkeypatch):
    from memorymaze_lewm import train as trainer
    monkeypatch.setattr(trainer,'cached_episode',lambda p:{
        'image':np.zeros((8,64,64,3),dtype=np.uint8),
        'action':np.zeros((8,6),dtype=np.float32),
        'targets_vec':np.tile(np.arange(8,dtype=np.float32)[:,None,None],(1,3,2)),
        'target_color':np.zeros((8,3)),
        'targets_pos':np.zeros((8,3,2)),
        'target_pos':np.zeros((8,2))})
    monkeypatch.setattr(trainer,'make_window',lambda d,s:(d['image'][s:s+4],d['action'][s+1:s+4]))
    monkeypatch.setattr(trainer,'preprocess',lambda images,size:torch.zeros((4,3,size,size)))
    batch=make_batch(['dummy'],np.random.default_rng(2),2,{'mean':[0]*6,'std':[1]*6},8,with_positions=True)
    assert batch[2].shape==(2,4,2)
    assert (batch[2][:,:,0]-batch[2][:,:1,0]).eq(torch.arange(4)).all()


def test_config_is_teammate_control_plus_position_only():
    root=Path(__file__).resolve().parents[1]
    b=json.loads((root/'configs/position_control.json').read_text())
    c=json.loads((root/'configs/spatial_control.json').read_text())
    assert b.pop('position_aux')=={'weight':.01,'scale':10.}
    b.pop('purpose');c.pop('purpose');assert b==c


def test_export_removes_head_and_factory():
    obj=ControlPositionLeWM.__new__(ControlPositionLeWM)
    nn.Module.__init__(obj)
    obj.position_head=nn.Linear(192,2)
    obj.fake_tensor=nn.Parameter(torch.ones(3))
    state,cfg=ControlPositionLeWM.inference_state(obj,{
        '_model_factory':'memorymaze_lewm.control_position:build_control_position',
        'encoder':{'size':'tiny'}})
    assert cfg=={'encoder':{'size':'tiny'}}
    assert 'fake_tensor' in state
    assert all(not k.startswith('position_head.') for k in state)


def test_factory_returns_no_dense_or_teacher(monkeypatch):
    from memorymaze_lewm import model as core
    from memorymaze_lewm.vendor.lewm import LeWM
    class FakeEncoder(nn.Module):
        def __init__(self):super().__init__();self.config=type('C',(),{'hidden_size':192})();self.dummy=nn.Parameter(torch.ones(1))
    b=LeWM(FakeEncoder(),nn.Linear(192,192),nn.Linear(6,192),nn.Identity(),nn.Identity())
    monkeypatch.setattr(core,'create_model',lambda c:b)
    from memorymaze_lewm.control_position import build_control_position
    m=build_control_position({'encoder':{'size':'tiny'}})
    assert isinstance(m,ControlPositionLeWM)
    assert not hasattr(m,'teacher') and not hasattr(m,'auxiliary_loss')
    assert not hasattr(m,'patch_predictor') and not hasattr(m,'spatial_fusion')
    assert torch.equal(m.position_head.weight,torch.zeros_like(m.position_head.weight))
    assert set(b.state_dict())<set(m.state_dict())
