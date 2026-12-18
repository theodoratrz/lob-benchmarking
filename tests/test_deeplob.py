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
    # 60,691 as Keras counts; PyTorch's LSTM adds a second bias vector (4 x 64).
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
                     "lr_schedule": "none", "monitor": "val_accuracy"}
    with pytest.raises(ValueError):
        training_setup({"monitor": "test_accuracy"})
