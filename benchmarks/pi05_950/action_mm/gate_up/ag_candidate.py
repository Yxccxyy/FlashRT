"""Experiment-only binding for the fixed 50-row action Gate/Up projection."""
import ctypes as C
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[2] / "runtime/action_gu/gu.so"
PACKED_SHAPE = (32, 2, 64, 128, 16)


def pack(combined):
    """Pair matching Gate and Up output channels and tile K in groups of 16."""
    import torch
    if combined.shape != (8192, 1024) or combined.dtype != torch.bfloat16:
        raise ValueError("expected concatenated BF16 Gate/Up weights [8192,1024]")
    return combined.reshape(2, 32, 128, 64, 16).permute(1, 0, 3, 2, 4).contiguous()


class GateUp:
    def __init__(self, early, reuse):
        if early not in (0, 1) or reuse not in (0, 1):
            raise ValueError("early and reuse must each be 0 or 1")
        self.early, self.reuse = int(early), int(reuse)
        self.library = C.CDLL(str(LIBRARY))
        self.launch = self.library.flashrt_action_gu
        self.launch.argtypes = [C.c_void_p] * 4 + [C.c_int] * 2
        self.launch.restype = C.c_int

    def __call__(self, x, packed):
        import torch
        if (x.device.type != "npu" or x.shape != (50, 1024)
                or x.dtype != torch.bfloat16 or not x.is_contiguous()):
            raise ValueError("expected contiguous BF16 NPU input [50,1024]")
        if (packed.shape != PACKED_SHAPE or packed.device != x.device
                or packed.dtype != x.dtype or not packed.is_contiguous()):
            raise ValueError(f"expected contiguous BF16 weights {PACKED_SHAPE} on the input device")
        out = x.new_empty((50, 4096))
        rc = self.launch(torch.npu.current_stream(x.device).npu_stream, x.data_ptr(),
                         packed.data_ptr(), out.data_ptr(), self.early, self.reuse)
        if rc:
            raise RuntimeError(f"action Gate/Up launch rejected arguments ({rc})")
        return out
