"""DeepLOB follows the published architecture (arXiv:1808.03668 v6, Figures 3 and 4)."""
import pytest
import torch
import torch.nn as nn

from src.deep.deeplob import DeepLOB
from src.deep.train import SETUP_DEFAULTS, training_setup


def _convs(module):
    return [(m.in_channels, m.out_channels, m.kernel_size, m.stride)
            for m in module.modules() if isinstance(m, nn.Conv2d)]


def test_conv_block_matches_figure_3():
    f = 16
    assert _convs(DeepLOB().conv) == [
        (1, f, (1, 2), (1, 2)), (f, f, (4, 1), (1, 1)), (f, f, (4, 1), (1, 1)),
        (f, f, (1, 2), (1, 2)), (f, f, (4, 1), (1, 1)), (f, f, (4, 1), (1, 1)),
        (f, f, (1, 10), (1, 1)), (f, f, (4, 1), (1, 1)), (f, f, (4, 1), (1, 1)),
    ]


def test_inception_and_lstm_match_figure_4_and_text():
    m = DeepLOB()
    assert [c[2] for c in _convs(m.branch3)] == [(1, 1), (3, 1)]
    assert [c[2] for c in _convs(m.branch5)] == [(1, 1), (5, 1)]
    assert [c[2] for c in _convs(m.branch_pool)] == [(1, 1)]
    pool = [x for x in m.branch_pool.modules() if isinstance(x, nn.MaxPool2d)][0]
    assert pool.kernel_size == (3, 1) and pool.stride == 1
    assert all(c[1] == 32 for c in _convs(m.branch3) + _convs(m.branch5) + _convs(m.branch_pool))
    assert m.lstm.hidden_size == 64 and m.lstm.num_layers == 1 and m.lstm.input_size == 96
    assert m.fc.out_features == 3
    assert all(x.negative_slope == 0.01 for x in m.modules() if isinstance(x, nn.LeakyReLU))
    assert not any(isinstance(x, (nn.BatchNorm2d, nn.Dropout)) for x in m.modules())


def test_parameter_count_about_60k():
    n = sum(p.numel() for p in DeepLOB().parameters())
    # The paper says "about 60,000". 60,691 is our count in Keras's convention;
    # PyTorch's LSTM adds a second bias vector (4 x 64), so it reports 60,947.
    assert n == 60_691 + 4 * 64


@pytest.mark.parametrize("T", [100, 10])
def test_time_length_is_kept_and_output_is_three_logits(T):
    m = DeepLOB(T=T).eval()
    x = torch.randn(4, 1, T, 40)
    assert m.conv(x).shape == (4, 16, T, 1)
    assert m(x).shape == (4, 3)


def test_conv_block_reach_in_time_follows_keras_same_padding():
    # Each 4x1 layer pads one row before and two after, so output step t reads
    # inputs t-1 .. t+2. After six such layers, a change at input step s can
    # only reach output steps s-12 .. s+6. Checked on the first step: it must
    # reach steps 0..6 and nothing later (float64, so tiny effects still show).
    torch.manual_seed(0)
    m = DeepLOB(T=30).double().eval()
    x = torch.randn(1, 1, 30, 40, dtype=torch.float64)
    y = x.clone()
    y[0, 0, 0] += 1.0
    changed = (m.conv(x) - m.conv(y)).abs()[0, :, :, 0].amax(dim=0) > 0
    assert changed[:7].all() and not changed[7:].any()


def test_training_setup_defaults_and_paper_values():
    assert training_setup({}) == SETUP_DEFAULTS
    paper = training_setup({"adam_eps": 1.0, "monitor": "val_accuracy", "class_weighted": False,
                            "label_smoothing": 0.0, "lr_schedule": "none"})
    assert paper == {"class_weighted": False, "label_smoothing": 0.0, "adam_eps": 1.0,
                     "adam_form": "pytorch", "lr_schedule": "none", "monitor": "val_accuracy"}
    with pytest.raises(ValueError):
        training_setup({"monitor": "test_accuracy"})
    with pytest.raises(ValueError):
        training_setup({"adam_form": "tf"})


def _config_params(model):
    import os

    import yaml

    from tests.conftest import ROOT
    with open(os.path.join(ROOT, "configs", "full.yaml")) as f:
        return yaml.safe_load(f)["models"][model]["params"]


def test_full_config_uses_keras_form_for_deeplob_only():
    from src.deep.optim import KerasAdam
    from src.deep.train import make_optimiser

    dl, cl = _config_params("deeplob"), _config_params("cnn_lstm")
    assert training_setup(dl)["adam_form"] == "keras" and dl["drop_last"] is False
    assert training_setup(cl)["adam_form"] == "pytorch" and "drop_last" not in cl   # default: drop it
    assert isinstance(make_optimiser(DeepLOB(), dl["lr"], training_setup(dl)), KerasAdam)
    assert type(make_optimiser(nn.Linear(2, 2), cl["lr"], training_setup(cl))) is torch.optim.Adam


def test_keras_default_initialisation():
    torch.manual_seed(0)
    m = DeepLOB()
    n = m.lstm.hidden_size
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            assert torch.count_nonzero(mod.bias) == 0
            # Glorot uniform: U(-a, a), a = sqrt(6 / (fan_in + fan_out)), fans over the whole kernel.
            w = mod.weight
            receptive = w[0, 0].numel() if w.dim() > 2 else 1
            a = (6.0 / ((w.shape[1] + w.shape[0]) * receptive)) ** 0.5
            assert w.abs().max() <= a and w.abs().max() > 0.8 * a
    a = (6.0 / (m.lstm.input_size + 4 * n)) ** 0.5
    assert m.lstm.weight_ih_l0.abs().max() <= a
    w_hh = m.lstm.weight_hh_l0.detach()                      # (4n, n): orthonormal columns
    assert torch.allclose(w_hh.T @ w_hh, torch.eye(n), atol=1e-5)
    bias = (m.lstm.bias_ih_l0 + m.lstm.bias_hh_l0).detach()  # gates: input, forget, cell, output
    assert torch.equal(bias[n:2 * n], torch.ones(n))
    assert torch.count_nonzero(bias[:n]) == 0 and torch.count_nonzero(bias[2 * n:]) == 0


def test_cnn_lstm_keeps_pytorch_default_initialisation():
    from src.deep.cnn_lstm import CNNLSTM
    torch.manual_seed(0)
    m = CNNLSTM()
    assert not hasattr(m, "keras_init")
    # torch's defaults draw conv, linear and LSTM biases at random (Keras's are zero).
    biases = [mod.bias for mod in m.modules() if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Linear))]
    biases += [mod.bias_ih_l0 for mod in m.modules() if isinstance(mod, nn.LSTM)]
    assert biases and all(torch.count_nonzero(b) == b.numel() for b in biases)
