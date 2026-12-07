"""Run only the requested custom kernel on the NPU during msprof capture."""
import ctypes as C
import sys

import torch
import torch_npu  # noqa: F401

library, kind, layout = sys.argv[1:]
layout = int(layout)
torch.manual_seed(19)
torch.set_num_threads(4)
rows = 666
x = torch.randn(rows, 2048).bfloat16()
h = torch.randn(rows, 16384).bfloat16()
if layout:
    h = h.view(rows, -1, layout).transpose(0, 1).contiguous()
if kind == "gu":
    args = (x, torch.randn(64, 2, 128, 256, 16).mul_(2048 ** -0.5).bfloat16(), h)
elif kind == "down":
    args = (h, torch.randn(8, 1024, 256, 16).mul_(16384 ** -0.5).bfloat16(), x, torch.empty_like(x))
else:
    raise ValueError(kind)
buffers = [t.npu() for t in args]
fn = getattr(C.CDLL(library), "layout_" + kind)
fn.argtypes = [C.c_void_p] * (len(args) + 1) + [C.c_int] * 2
fn.restype = C.c_int
stream = torch.npu.current_stream().npu_stream
torch.npu.synchronize()
for _ in range(8):
    if fn(stream, *(t.data_ptr() for t in buffers), rows, layout):
        raise RuntimeError((kind, layout))
torch.npu.synchronize()
