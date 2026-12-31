"""Simple checks of the FLOPs counter on tiny made-up models. Skipped if PyTorch is not installed."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from rash_eval.complexity import check_flops, count_flops, count_parameters  # noqa: E402


def test_one_linear_layer_by_hand():
    # 3 inputs x 10 -> 5 needs 3 x 10 x 5 = 150 multiplications + 150 additions
    layer = torch.nn.Linear(10, 5, bias=False)
    assert count_flops(lambda: layer(torch.rand(3, 10))) == 300


def test_one_convolution_by_hand():
    # 8 x 8 output pixels, 3 x 3 kernel, 3 -> 4 channels: 64 x 9 x 3 x 4 = 6,912 multiplications
    layer = torch.nn.Conv2d(3, 4, 3, padding=1, bias=False)
    assert count_flops(lambda: layer(torch.rand(1, 3, 8, 8))) == 2 * 6912


def test_every_generated_token_is_counted():
    layer = torch.nn.Linear(10, 10, bias=False)

    def generate(tokens):
        for _ in range(tokens):
            layer(torch.rand(1, 10))
    assert count_flops(lambda: generate(7)) == 7 * count_flops(lambda: generate(1))


def test_two_models_add_up():
    a, b = torch.nn.Linear(10, 5, bias=False), torch.nn.Linear(10, 5, bias=False)
    x = torch.rand(1, 10)
    assert count_flops(lambda: (a(x), b(x))) == 2 * count_flops(lambda: a(x))


def test_parameters_count_shared_weights_once():
    a, b = torch.nn.Linear(10, 5, bias=False), torch.nn.Linear(10, 5, bias=False)
    assert count_parameters(a, b) == 100
    b.weight = a.weight
    assert count_parameters(a, b) == 50


def test_warning_when_operations_were_missed():
    assert check_flops(measured=2000, parameters_used=100, tokens=10)
    assert not check_flops(measured=100, parameters_used=100, tokens=10)
