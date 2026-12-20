"""
KerasAdam against a direct transcription of the Keras 2.2.4 Adam update
(keras/optimizers.py, Adam.get_updates, amsgrad off, no decay):

    lr_t = lr * (K.sqrt(1. - K.pow(self.beta_2, t)) / (1. - K.pow(self.beta_1, t)))
    m_t = (self.beta_1 * m) + (1. - self.beta_1) * g
    v_t = (self.beta_2 * v) + (1. - self.beta_2) * K.square(g)
    p_t = p - lr_t * m_t / (K.sqrt(v_t) + self.epsilon)
"""
import io

import numpy as np
import pytest
import torch

from src.deep.optim import KerasAdam


def keras_224_adam(p0, grads, lr, beta_1, beta_2, epsilon):
    p, m, v = p0.copy(), np.zeros_like(p0), np.zeros_like(p0)
    out = []
    for t, g in enumerate(grads, start=1):
        lr_t = lr * (np.sqrt(1. - np.power(beta_2, t)) / (1. - np.power(beta_1, t)))
        m = (beta_1 * m) + (1. - beta_1) * g
        v = (beta_2 * v) + (1. - beta_2) * np.square(g)
        p = p - lr_t * m / (np.sqrt(v) + epsilon)
        out.append(p.copy())
    return out


def _steps(opt_cls, p0, grads, **kw):
    p = torch.tensor(p0, dtype=torch.float64, requires_grad=True)
    opt = opt_cls([p], **kw)
    out = []
    for g in grads:
        p.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
        out.append(p.detach().numpy().copy())
    return out


@pytest.mark.parametrize("eps", [1.0, 1e-7])
def test_keras_adam_matches_keras_224_update(eps):
    rng = np.random.default_rng(0)
    p0 = rng.normal(size=(3, 4))
    grads = [rng.normal(scale=s, size=(3, 4)) for s in (1.0, 0.1, 2.0, 0.01, 0.5, 1.0)]
    ref = keras_224_adam(p0, grads, lr=0.01, beta_1=0.9, beta_2=0.999, epsilon=eps)
    got = _steps(KerasAdam, p0, grads, lr=0.01, betas=(0.9, 0.999), eps=eps)
    for t, (r, g) in enumerate(zip(ref, got), start=1):
        np.testing.assert_allclose(g, r, rtol=1e-12, atol=1e-15, err_msg=f"step {t}")


def test_keras_form_differs_from_torch_adam_with_eps_1():
    # The reason for KerasAdam: with epsilon 1, torch's Adam takes much larger
    # early steps (it adds epsilon after the bias correction).
    p0 = np.zeros((2, 2))
    grads = [np.full((2, 2), 0.1)]
    keras = keras_224_adam(p0, grads, lr=0.01, beta_1=0.9, beta_2=0.999, epsilon=1.0)[0]
    torch_adam = _steps(torch.optim.Adam, p0, grads, lr=0.01, eps=1.0)[0]
    assert np.abs(torch_adam).min() > 10 * np.abs(keras).max()


def test_keras_adam_state_round_trips():
    # The optimiser state is saved for resuming; a restored optimiser continues identically.
    rng = np.random.default_rng(1)
    p0, grads = rng.normal(size=5), [rng.normal(size=5) for _ in range(4)]
    p = torch.tensor(p0, requires_grad=True)
    opt = KerasAdam([p], lr=0.01, eps=1.0)
    for g in grads[:2]:
        p.grad = torch.tensor(g)
        opt.step()
    q = torch.tensor(p.detach().numpy().copy(), requires_grad=True)
    opt2 = KerasAdam([q], lr=0.01, eps=1.0)
    buf = io.BytesIO()                    # through bytes, as resume_state.pt is
    torch.save(opt.state_dict(), buf)
    buf.seek(0)
    opt2.load_state_dict(torch.load(buf))
    for g in grads[2:]:
        p.grad, q.grad = torch.tensor(g), torch.tensor(g)
        opt.step()
        opt2.step()
    assert torch.equal(p, q)
