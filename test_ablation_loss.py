"""CPU unit test: verify position-only/direction-only masking and gradients."""
import torch
from rlewm_belief.train_motion import loss_values


class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.d = torch.nn.Parameter(torch.tensor(0.4))

    def encode(self, inputs):
        b = inputs['pixels'].shape[0]
        seq = torch.arange(8, dtype=torch.float32).view(1, 8, 1).expand(b, -1, 4)
        return {'emb': seq.detach(), 'act_emb': torch.ones((b, 7, 4))}

    def initial_memory(self, batch, device, dtype):
        return torch.zeros(batch, 4, device=device, dtype=dtype)

    def predict_with_belief(self, latent, action, hidden):
        hidden = hidden + action * self.d
        return latent + hidden * self.d, hidden


class DummyHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 4)

    def forward(self, states):
        return self.layer(states)


def main():
    torch.manual_seed(123)
    model = DummyModel()
    head = DummyHead()
    pixels = torch.ones(2, 8, 4)
    actions = torch.ones(2, 7, 4)
    poses = torch.arange(8, dtype=torch.float32).view(1, 8, 1).repeat(2, 1, 2) / 7
    directions = torch.zeros(2, 8, 2)
    directions[..., 0] = 1
    for pw, dw in [(1, 0), (0, 1), (1, 1)]:
        model.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        total, mse, reg, std, motion, pos, direction = loss_values(
            model, head, pixels, actions, poses, directions,
            lambda x: x.sum()*0, 0.0, 0.1, dw, position_weight=pw)
        assert torch.allclose(motion, pw * pos + dw * direction)
        assert torch.allclose(total, mse + .1 * (pw * pos + dw * direction))
        total.backward()
        assert torch.isfinite(model.d.grad).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
        print(f'OK pos={pw} dir={dw}, total={total.item():.6f}, pos={pos.item():.6f}, direction={direction.item():.6f}')


if __name__ == '__main__':
    main()
