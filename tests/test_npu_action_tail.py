"""CPU checks for the specialized action projection and Euler ABI."""
from types import SimpleNamespace

import pytest
import torch

from flash_rt.npu.core import action_tail


@pytest.mark.parametrize(("shape", "lanes"), [((1024, 32), 8), ((32, 1024), 16)])
def test_pack_places_k_panels_inside_each_output_block(shape, lanes):
    dense = torch.arange(shape[0] * shape[1]).reshape(shape)
    packed = action_tail._pack(dense, lanes)
    assert packed.is_contiguous()
    assert packed.shape == (shape[0] // 32, shape[1] // lanes, 32, lanes)
    torch.testing.assert_close(packed.transpose(1, 2).reshape(shape), dense)


@pytest.mark.parametrize("chunk", [10, 50])
def test_cpu_pointer_rejected_before_launch(chunk):
    op = action_tail.ActionTail950.__new__(action_tail.ActionTail950)
    op.chunk = chunk
    op.device = torch.device("cpu")
    with pytest.raises(ValueError, match="NPU"):
        op.input(torch.empty(chunk, 32))
    with pytest.raises(ValueError, match="NPU"):
        op.update(torch.empty(chunk, 1024, dtype=torch.bfloat16), torch.empty(chunk, 32), 0.1)


@pytest.mark.parametrize("mean_std", [True, False])
@pytest.mark.parametrize("chunk", [10, 50])
def test_final_update_writes_raw_and_robot_buffers(monkeypatch, mean_std, chunk):
    def check(t, shape, dtype, device):
        assert t.shape == shape and t.dtype == dtype and t.device == device and t.is_contiguous()

    monkeypatch.setattr(action_tail, "_check", check)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        current_stream=lambda device: SimpleNamespace(npu_stream=41)), raising=False)
    op = action_tail.ActionTail950.__new__(action_tail.ActionTail950)
    op.chunk = chunk
    op.device = torch.device("cpu")
    op.wo, op.bo = torch.empty(1), torch.empty(1)
    calls = []
    op._update = lambda *args: calls.append(args) or 0
    hidden = torch.empty(chunk, 1024, dtype=torch.bfloat16)
    state, output, robot = torch.empty(chunk, 32), torch.empty(chunk, 32), torch.empty(chunk, 7)
    scale, offset = torch.arange(7).float(), torch.arange(7).float() - 2
    params = action_tail.robot_parameters(scale, offset, mean_std, robot)
    for tile, value in zip(params[:2], (scale, offset)):
        torch.testing.assert_close(tile[:, :7], value.expand(16, 7))
    intermediate = op.update(hidden, state, 0.1)
    assert intermediate is not state
    assert calls[-1][-5:] == (None, None, None, 0.1, 0)
    assert op.update(hidden, intermediate, 0.1, output, params) is output
    assert calls[-1] == (41, hidden.data_ptr(), op.wo.data_ptr(), op.bo.data_ptr(),
                         intermediate.data_ptr(), output.data_ptr(), params[0].data_ptr(),
                         params[1].data_ptr(), robot.data_ptr(), 0.1, 1 if mean_std else 2)
