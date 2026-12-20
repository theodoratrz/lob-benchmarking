"""
Adam as Keras 2.2.4 implements it (keras/optimizers.py, Adam.get_updates):

    lr_t = lr * sqrt(1 - beta_2^t) / (1 - beta_1^t)
    m_t  = beta_1 * m + (1 - beta_1) * g
    v_t  = beta_2 * v + (1 - beta_2) * g^2
    p_t  = p - lr_t * m_t / (sqrt(v_t) + epsilon)

Epsilon is added to sqrt(v_t) before the bias correction, which Keras folds
into lr_t. torch.optim.Adam adds it to sqrt(v_t / (1 - beta_2^t)) instead, so
with the same epsilon the two differ while 1 - beta_2^t is far from 1: in
PyTorch terms, Keras's epsilon is epsilon / sqrt(1 - beta_2^t) (31.6 x at step
1, 3.2 x at step 100, 1.26 x at step 1,000 with beta_2 = 0.999). The DeepLOB
paper sets epsilon to 1 and used Keras (Sec. V-A), so DeepLOB uses this form.
Defaults as Keras 2.2.4; no decay, no AMSGrad (Keras's defaults).
"""
from __future__ import annotations

import math

import torch


class KerasAdam(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.001, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-7):
        if lr <= 0 or eps < 0 or not (0 <= betas[0] < 1 and 0 <= betas[1] < 1):
            raise ValueError(f"invalid KerasAdam settings lr={lr} betas={betas} eps={eps}")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                lr_t = group["lr"] * math.sqrt(1.0 - beta2 ** t) / (1.0 - beta1 ** t)
                m, v, g = state["m"], state["v"], p.grad
                m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                p.addcdiv_(m, v.sqrt().add_(group["eps"]), value=-lr_t)
        return loss
