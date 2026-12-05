"""Benchmark-only binding of the 950DT action expert Down candidates."""
import ctypes as C
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[2] / "runtime/action_mm/down.so"
SPLITS = (1, 2, 4, 8)


def packed_shape(splits):
    if splits not in SPLITS:
        raise ValueError("splits must be 1, 2, 4 or 8")
    return (32 // splits, 256, 32 * splits, 16)


def pack(weight, splits):
    """Convert [N,K] to [N tile,K/16,local N,16] once before capture."""
    import torch
    tiles, _, width, _ = packed_shape(splits)
    if weight.shape != (1024, 4096) or weight.dtype != torch.bfloat16:
        raise ValueError("expected BF16 Down weights [1024,4096]")
    return weight.reshape(tiles, width, 256, 16).transpose(1, 2).contiguous()


class Down:
    def __init__(self, splits, dynamic=0):
        self.shape = packed_shape(splits)
        if dynamic not in (0, 1):
            raise ValueError("dynamic must be 0 or 1")
        self.splits = splits
        self.dynamic = int(dynamic)
        self.library = C.CDLL(str(LIBRARY))
        self.launch = self.library.flashrt_action_down
        self.launch.argtypes = [C.c_void_p] * 5 + [C.c_int] * 3
        self.launch.restype = C.c_int

    def __call__(self, x, packed):
        import torch
        if (x.device.type != "npu" or x.shape != (50, 4096)
                or x.dtype != torch.bfloat16 or not x.is_contiguous()):
            raise ValueError("expected contiguous BF16 NPU input [50,4096]")
        if (packed.shape != self.shape or packed.device != x.device
                or packed.dtype != x.dtype or not packed.is_contiguous()):
            raise ValueError(f"expected contiguous BF16 weights {self.shape} on the input device")
        # Allocate on the launch stream. During capture the graph pool owns
        # this storage, which can be reused after the in-kernel reduction.
        out = x.new_empty((50, 1024))
        partial = (x.new_empty((self.splits, 50, 1024), dtype=torch.float32)
                   if self.splits > 1 else None)
        rc = self.launch(torch.npu.current_stream(x.device).npu_stream,
                         x.data_ptr(), packed.data_ptr(),
                         partial.data_ptr() if partial is not None else None,
                         out.data_ptr(), self.splits, self.dynamic, x.shape[0])
        if rc:
            raise RuntimeError(f"action Down launch rejected arguments ({rc})")
        return out
