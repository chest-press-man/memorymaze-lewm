import torch

from rlewm.model import initialize_rlewm
from rlewm.train import loss_values
from memorymaze_lewm.vendor.sigreg import SIGReg

device = torch.device("cuda")

model, cfg, _ = initialize_rlewm("data/pretrained/cube")
model = model.to(device)
model.train()

regularizer = SIGReg(num_proj=16).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

# Test with synthetic 4-frame observations.
pixels = torch.randn(2, 4, 3, 224, 224, device=device)
actions = torch.randn(2, 3, 6, device=device)

for step in range(2):
    optimizer.zero_grad()

    total, mse, reg, std = loss_values(
        model, pixels, actions, regularizer, 0.1
    )

    total.backward()

    gru_grad = model.memory.weight_ih.grad
    projection_grad = model.memory_to_latent.weight.grad

    print(f"Step {step + 1}")
    print(f"  Total Loss: {total.item():.6f}")
    print(f"  Prediction MSE: {mse.item():.6f}")
    print(f"  SIGReg Loss: {reg.item():.6f}")
    print(f"  Projection gradient: {projection_grad.norm().item():.6f}")
    print(f"  GRU gradient: {gru_grad.norm().item() if gru_grad is not None else None}")

    optimizer.step()

print("Forward / Backward test completed")
