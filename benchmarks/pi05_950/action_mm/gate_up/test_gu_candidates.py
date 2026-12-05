"""CPU contracts for the action Gate/Up benchmark."""
import pytest
import torch

from ag_candidate import GateUp, pack
from measure_gu import difference


def test_paired_panels_cover_all_channels_and_k():
    torch.set_num_threads(2)
    combined = torch.randn(8192, 1024).bfloat16()
    packed = pack(combined)
    assert packed.shape == (32, 2, 64, 128, 16)
    assert packed.is_contiguous()
    for tile in range(32):
        for part in (0, 1):
            start = part * 4096 + tile * 128
            actual = packed[tile, part].transpose(0, 1).reshape(128, 1024)
            assert torch.equal(actual, combined[start:start + 128])


@pytest.mark.parametrize("early,reuse", [(2, 0), (-1, 1), (0, -1), (1, 2)])
def test_invalid_config_rejected_before_library_load(early, reuse):
    with pytest.raises(ValueError):
        GateUp(early, reuse)


def test_weight_contract():
    with pytest.raises(ValueError):
        pack(torch.empty(4096, 1024, dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        pack(torch.empty(8192, 1024, dtype=torch.float32))


def test_compare_reports_signed_zero_and_matching_projection():
    ref = torch.tensor([[1., 0.]], dtype=torch.bfloat16)
    actual = torch.tensor([[1., -0.]], dtype=torch.bfloat16)
    assert difference(ref, ref.clone(), lambda: pytest.fail("unexpected diagnostic")) is None
    diff = difference(ref, actual, lambda: torch.tensor([[1., 2., 3., 4.]]))
    assert diff["count"] == 1 and diff["max_abs"] == 0
    first, = diff["examples"]
    assert first["index"] == [0, 1]
    assert first["expected_bits"] == 0 and first["actual_bits"] == 32768
    assert first["gate"] == 2. and first["up"] == 4.
