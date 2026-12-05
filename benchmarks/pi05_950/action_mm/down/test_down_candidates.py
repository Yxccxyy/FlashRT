"""CPU checks for the Down experiment. No NPU or native library required."""
import pytest
import torch

from action_down_candidate import Down, pack
from measure_down import difference


@pytest.mark.parametrize("splits", [1, 2, 4, 8])
def test_cube_panels(splits):
    torch.set_num_threads(2)
    weight = torch.randn(1024, 4096).bfloat16()
    packed = pack(weight, splits)
    width = 32 * splits
    assert packed.shape == (32 // splits, 256, width, 16)
    assert packed.is_contiguous()
    for tile in (0, 32 // splits - 1):
        for k in (0, 4096 - 256):
            offset = tile * width * 4096 + k * width
            panel = packed.flatten()[offset:offset + 256 * width].view(16, width, 16)
            expected = weight[tile * width:(tile + 1) * width, k:k + 256]
            assert torch.equal(panel.transpose(0, 1).reshape(width, 256), expected)


@pytest.mark.parametrize("splits,dynamic", [(0, 0), (3, 1), (16, 0), (8, 2)])
def test_reject_bad_config(splits, dynamic):
    with pytest.raises(ValueError):
        Down(splits, dynamic)


def test_reject_bad_weights():
    with pytest.raises(ValueError):
        pack(torch.empty(1024, 4096), 1)
    with pytest.raises(ValueError):
        pack(torch.empty(4096, 1024, dtype=torch.bfloat16), 8)


def test_signed_zero_is_a_bitwise_difference():
    x = torch.tensor([[0.0]], dtype=torch.bfloat16)
    assert difference(x, x.clone()) is None
    diff = difference(x, -x)
    assert diff["count"] == 1 and diff["max_abs"] == 0.0
