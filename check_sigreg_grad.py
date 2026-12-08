"""Run with the project's environment; verify SIGReg really provides gradients.

This is not a substitute for a 2-update full-pipeline smoke test.
"""
import torch
from memorymaze_lewm.vendor.sigreg import SIGReg

x = torch.randn(5, 2, 192, requires_grad=True)
reg = SIGReg(num_proj=32)
y = reg(x.float())
print('SIGReg raw:', float(y.detach()))
if not torch.isfinite(y):
    raise RuntimeError('Nonfinite SIGReg on synthetic predicted features')
grad = torch.autograd.grad(y, x, allow_unused=True)[0]
if grad is None or not torch.isfinite(grad).all() or not (grad.abs().sum() > 0):
    raise RuntimeError('SIGReg does not supply usable gradients for [T=5,B=2,D=192]')
print('SIGReg input grad abs mean:', float(grad.abs().mean()))
print('SIGReg input grad abs max:', float(grad.abs().max()))
print('PASS: SIGReg path differentiable; verify end-to-end train separately')
