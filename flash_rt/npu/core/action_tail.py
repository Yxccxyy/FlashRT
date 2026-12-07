"""Capture-time adapters for the 10- and 50-action input projection and Euler step."""
import ctypes as C

import torch

from .native_kernels import _Dispatch950, _NativeLibrary


def _pack(w, lanes):
    return w.reshape(-1, 32, w.shape[1] // lanes, lanes).transpose(1, 2).contiguous()


def _check(t, shape, dtype, device):
    if (t.shape != shape or t.dtype != dtype or t.device != device
            or device.type != "npu" or not t.is_contiguous()):
        raise ValueError(f"expected contiguous {dtype} NPU tensor {shape} on {device}")


def robot_parameters(scale, offset, mean_std, robot):
    """Replicate one tile for Vector reads. Only its first seven columns are used."""

    def tile(t):
        _check(t, (7,), torch.float32, robot.device)
        return torch.nn.functional.pad(t, (0, 25)).repeat(16, 1)

    if robot.shape[0] not in (10, 50):
        raise ValueError("expected 10 or 50 robot actions")
    _check(robot, (robot.shape[0], 7), torch.float32, robot.device)
    return tile(scale), tile(offset), robot, 1 if mean_std else 2


class ActionTail950(_Dispatch950, _NativeLibrary):
    def __init__(self, weights, chunk=50):
        super().__init__()
        if chunk not in (10, 50):
            raise ValueError("expected 10 or 50 actions")
        self.chunk = chunk
        suffix = "_10" if chunk == 10 else ""
        try:
            self._input = getattr(self.library, "flashrt_npu_action_input" + suffix)
            self._update = getattr(self.library, "flashrt_npu_action_update" + suffix)
        except AttributeError as exc:
            raise ImportError(f"Rebuild {self.library._name} with {self.build_script}") from exc
        self._input.argtypes = [C.c_void_p] * 5
        self._update.argtypes = [C.c_void_p] * 9 + [C.c_float, C.c_int]
        self._input.restype = self._update.restype = C.c_int
        wi, self.bi = (weights["action_in_proj." + k] for k in ("weight", "bias"))
        wo, self.bo = (weights["action_out_proj." + k] for k in ("weight", "bias"))
        self.device = wi.device
        _check(wi, (1024, 32), torch.float32, self.device)
        _check(wo, (32, 1024), torch.bfloat16, self.device)
        _check(self.bi, (1024,), torch.float32, self.device)
        _check(self.bo, (32,), torch.float32, self.device)
        self.wi, self.wo = _pack(wi, 8), _pack(wo, 16)

    def input(self, state):
        _check(state, (self.chunk, 32), torch.float32, self.device)
        act = state.new_empty(self.chunk, 1024)
        args = state, self.wi, self.bi, act
        if self._input(torch.npu.current_stream(self.device).npu_stream, *(t.data_ptr() for t in args)):
            raise RuntimeError("action input launch rejected")
        return act

    def update(self, hidden, state, dt, output=None, robot=None):
        _check(hidden, (self.chunk, 1024), torch.bfloat16, self.device)
        _check(state, (self.chunk, 32), torch.float32, self.device)
        if output is None:
            output = torch.empty_like(state)
        _check(output, (self.chunk, 32), torch.float32, self.device)
        args = hidden, self.wo, self.bo, state, output
        extra = (None, None, None)
        mode = 0
        if robot is not None:
            scale, offset, actions, mode = robot
            if mode not in (1, 2):
                raise ValueError("invalid robot action normalization mode")
            _check(scale, (16, 32), torch.float32, self.device)
            _check(offset, (16, 32), torch.float32, self.device)
            _check(actions, (self.chunk, 7), torch.float32, self.device)
            extra = scale.data_ptr(), offset.data_ptr(), actions.data_ptr()
        if self._update(torch.npu.current_stream(self.device).npu_stream, *(t.data_ptr() for t in args),
                        *extra, dt, mode):
            raise RuntimeError("action update launch rejected")
        return output
