"""CPU-only synthetic check: no dataset or pretrained weights required."""
import torch
from rlewm_belief.train_motion import MotionHead, loss_values

class ToyBelief(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(3, 192)
        self.action_encoder_layer = torch.nn.Linear(6, 192)
        self.memory = torch.nn.GRUCell(384, 1024)
        self.belief_to_latent = torch.nn.Linear(1024, 192)
    def encode(self, inp):
        return {'emb': self.encoder(inp['pixels']), 'act_emb': self.action_encoder_layer(inp['action'])}
    def initial_memory(self, batch, device, dtype):
        return torch.zeros(batch, 1024, device=device, dtype=dtype)
    def predict_with_belief(self, z, a, h):
        h = self.memory(torch.cat((z, a), dim=-1), h)
        return self.belief_to_latent(h),h

class ZeroReg(torch.nn.Module):
    def forward(self,x):return x.sum()*0

torch.manual_seed(42)
model=ToyBelief();head=MotionHead()
for p in model.encoder.parameters():p.requires_grad_(False)
for p in model.action_encoder_layer.parameters():p.requires_grad_(False)
B=4
pixels=torch.randn(B,8,3)
actions=torch.randn(B,7,6)
poses=torch.zeros(B,8,2)
poses[:,:,0]=torch.arange(8)*0.25
heading=torch.zeros(B,8,2)
heading[:,:,0]=1
out=loss_values(model,head,pixels,actions,poses,heading,ZeroReg(),0.09,0.1,1.0)
assert len(out)==7 and torch.isfinite(out[0])
assert out[4].item()>0
out[4].backward()
for key, obj in [('GRU',model.memory),('Motion head',head)]:
    norm=sum(float(p.grad.abs().sum()) for p in obj.parameters() if p.grad is not None)
    print(f'{key}: motion-gradient L1 sum={norm:.6f}')
    assert norm>0
print('PASS: cumulative motion loss differentiates through GRU and motion head')
