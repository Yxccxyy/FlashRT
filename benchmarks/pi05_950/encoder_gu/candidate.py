"""Benchmark-only Gate/Up candidate. No serving flags or production library changes."""
import ctypes as C
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[1] / "runtime/gu950/gu.so"


class EncoderGU950:
    def __init__(self, tile_m, blocks, reuse, early):
        if (tile_m not in (96, 112, 128) or not 1 <= blocks <= 32
                or reuse not in (0, 1) or early not in (0, 1)):
            raise ValueError("invalid Gate/Up tiling or schedule")
        from flash_rt.npu.core import abi
        self.config = tile_m, blocks, int(reuse), int(early)
        self.library = C.CDLL(str(LIBRARY))
        abi.verify(self.library, "encoder Gate/Up experiment", expected_soc=abi.SOC_950DT)
        self.launch = self.library.flashrt_npu_encoder_gu
        self.launch.argtypes = [C.c_void_p] * 4 + [C.c_int] * 5
        self.launch.restype = C.c_int

    def __call__(self, x, weight):
        import torch
        from flash_rt.npu.core.native_kernels import check_encoder_gu
        check_encoder_gu(x, weight)
        out = x.new_empty((x.shape[0], 16384))
        rc = self.launch(torch.npu.current_stream(x.device).npu_stream, x.data_ptr(),
                         weight.data_ptr(), out.data_ptr(), x.shape[0], *self.config)
        if rc:
            raise RuntimeError(f"mixed Gate/Up launch rejected arguments ({rc})")
        return out
