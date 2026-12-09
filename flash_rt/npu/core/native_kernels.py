"""Setup/capture adapters for the standalone checked NPU pointer ABI."""
from dataclasses import dataclass
import ctypes as C
import os
from pathlib import Path

from flash_rt.npu.core import abi


class _NativeLibrary:
    soc = abi.SOC_VERSION
    filename = "libflashrt_npu.so"
    override = "FLASHRT_NPU_LIBRARY"
    build_script = "scripts/npu/build.sh"

    def __init__(self):
        library = os.environ.get(self.override)
        path = Path(library) if library else Path(__file__).parents[1] / "lib" / self.filename
        try:
            self.library = C.CDLL(str(path))
        except OSError as exc:
            raise ImportError(
                f"Cannot load {path} for {self.soc}: {exc}. "
                f"Build with {self.build_script} or set {self.override}."
            ) from exc
        abi.verify(self.library, "dispatch", expected_soc=self.soc)


class _Dispatch950:
    soc = abi.SOC_950DT
    filename = "libflashrt_npu_950.so"
    override = "FLASHRT_NPU_LIBRARY_950"
    build_script = "scripts/npu/build_950.sh"


class RowQuantizer(_NativeLibrary):
    def __init__(self):
        super().__init__()
        self.launch = self.library.flashrt_npu_quantize_rows
        self.launch.argtypes = [C.c_void_p] * 4 + [C.c_int] * 2
        self.launch.restype = C.c_int

    def __call__(self, x, inverse_scales):
        # Invoked during eager calibration validation and graph construction,
        # never from the raw AscendCL replay path.
        import torch
        if (x.dtype != torch.bfloat16 or x.ndim != 2 or not x.is_contiguous()
                or x.shape[1] % 32 or x.device.type != "npu"):
            raise ValueError("row quantization requires a contiguous BF16 NPU matrix with K divisible by 32")
        if (inverse_scales.dtype != torch.float32 or not inverse_scales.is_contiguous()
                or inverse_scales.shape != (x.shape[0],) or inverse_scales.device != x.device):
            raise ValueError("row scales must be a contiguous FP32 vector on the input device")
        out = torch.empty_like(x, dtype=torch.int8)
        code = self.launch(torch.npu.current_stream(x.device).npu_stream,
                           x.data_ptr(), inverse_scales.data_ptr(), out.data_ptr(),
                           x.shape[0], x.shape[1])
        if code:
            raise RuntimeError(f"native row quantization rejected arguments: {code}")
        return out


def _check_decoder_cache(cos, sin, keys, values, prefix, rows, device):
    import torch
    if prefix < 0 or rows <= 0 or prefix + rows > 2**31 - 1:
        raise ValueError("invalid KV prefix or action row count")
    for tensor, dtype in ((cos, torch.float32), (sin, torch.float32),
                           (keys, torch.bfloat16), (values, torch.bfloat16)):
        if (tensor is None or tensor.dtype != dtype or not tensor.is_contiguous() or tensor.ndim != 2
                or tensor.shape[1] != 256 or tensor.shape[0] < prefix + rows
                or tensor.device != device):
            raise ValueError("invalid rotary table or KV buffer")


class DecoderRope(_NativeLibrary):
    """Fused merged-QKV split, FP32 rotary math and in-place KV append."""
    def __init__(self):
        super().__init__()
        try:
            self.launch = self.library.flashrt_npu_decoder_rope
        except AttributeError as exc:
            raise ImportError(
                f"{self.library._name} lacks flashrt_npu_decoder_rope. "
                f"Rebuild with {self.build_script}."
            ) from exc
        self.launch.argtypes = [C.c_void_p] * 7 + [C.c_int] * 2
        self.launch.restype = C.c_int

    def __call__(self, qkv, cos, sin, keys, values, prefix):
        import torch
        if (qkv.dtype != torch.bfloat16 or qkv.ndim != 2 or qkv.shape[1] != 2560
                or not qkv.is_contiguous() or qkv.device.type != "npu"):
            raise ValueError("decoder rotary input must be a contiguous BF16 NPU (rows,2560) matrix")
        rows = qkv.shape[0]
        _check_decoder_cache(cos, sin, keys, values, prefix, rows, qkv.device)
        query = torch.empty((rows, 2048), dtype=qkv.dtype, device=qkv.device)
        code = self.launch(torch.npu.current_stream(qkv.device).npu_stream,
            qkv.data_ptr(), cos.data_ptr(), sin.data_ptr(), query.data_ptr(),
            keys.data_ptr(), values.data_ptr(), prefix, rows)
        if code:
            raise RuntimeError(f"native decoder rotary rejected arguments: {code}")
        return query


class DecoderRope950(_Dispatch950, DecoderRope):
    """950DT implementation of the merged-QKV rotary and KV append contract."""


def prefix_length_ptr(valid, device):
    """Validate graph storage without synchronizing to read its changing value."""
    import torch
    if valid.device != device or valid.dtype != torch.int32 or valid.numel() != 1:
        raise ValueError("expected one int32 prefix length on the attention device")
    return valid.data_ptr()


class GemmaBlock950:
    """Optional single-layer BF16 kernel, sharing the split path's packed weights."""

    @classmethod
    def try_create(cls, library):
        # The build macro controls export. Older and split-only libraries
        # keep working without a second runtime feature flag.
        launch = getattr(library, "flashrt_npu_gemma_block", None)
        if launch is None:
            return None
        return cls(launch, getattr(library, "flashrt_npu_gemma_block_valid", None))

    def __init__(self, launch, launch_valid=None):
        self.launch = launch
        self.launch.argtypes = [C.c_void_p] * 14 + [C.c_int]
        self.launch_valid = launch_valid
        if launch_valid is not None:
            launch_valid.argtypes = self.launch.argtypes + [C.c_void_p]
            launch_valid.restype = C.c_int
        self.launch.restype = C.c_int

    @staticmethod
    def supports_rows(rows):
        return 513 <= rows <= 768

    def __call__(self, x, gamma_a, qkv, cos, sin, keys, values, o_weight, gamma_f, gu_weight, down_weight, *, valid=None):
        import torch
        check_encoder_gu(x, gu_weight)
        rows = x.shape[0]
        if not self.supports_rows(rows):
            raise ValueError("expected 513..768 Gemma prefix rows")
        _check_decoder_cache(cos, sin, keys, values, 0, rows, x.device)
        for name, tensor, shape in (
            ("attention gamma", gamma_a, (2048,)),
            ("QKV", qkv, (10, 128, 256, 16)),
            ("O", o_weight, (8, 128, 256, 16)),
            ("MLP gamma", gamma_f, (2048,)),
            ("Down", down_weight, (8, 1024, 256, 16)),
        ):
            if (tensor.shape != shape or tensor.device != x.device
                    or tensor.dtype != x.dtype or not tensor.is_contiguous()):
                raise ValueError(f"invalid packed Gemma block {name}")
        out = torch.empty_like(x)
        # The graph allocator can recycle this scratch across sequential layers.
        workspace = x.new_empty((rows, 2 * 2048 + 16384))
        args = (x, gamma_a, qkv, cos, sin, keys, values, o_weight, gamma_f,
                gu_weight, down_weight, out, workspace)
        launch, extra = self.launch, ()
        if valid is not None:
            if self.launch_valid is None:
                raise RuntimeError("Rebuild the 950 library for fixed-length Gemma blocks")
            launch, extra = self.launch_valid, (prefix_length_ptr(valid, x.device),)
        rc = launch(torch.npu.current_stream(x.device).npu_stream,
                    *(t.data_ptr() for t in args), rows, *extra)
        if rc:
            raise RuntimeError(f"Gemma block launch rejected arguments ({rc})")
        return out


class EncoderCV950(_Dispatch950, _NativeLibrary):
    """Experimental mixed Cube/Vector BF16 projection and prefix cache write."""

    def __init__(self, tile_m=112, blocks=30):
        if tile_m not in (32, 64, 96, 112, 128) or not 1 <= blocks <= 32:
            raise ValueError("expected tile_m in (32,64,96,112,128) and 1..32 Cube blocks")
        super().__init__()
        self.tile_m, self.blocks = tile_m, blocks
        self.gemma_block = GemmaBlock950.try_create(self.library)
        try:
            self.launch = self.library.flashrt_npu_encoder_cv
        except AttributeError as exc:
            raise ImportError(f"Rebuild {self.library._name} with {self.build_script}") from exc
        self.launch.argtypes = [C.c_void_p] * 8 + [C.c_int] * 3
        self.launch.restype = C.c_int

    def __call__(self, x, weight, cos, sin, keys, values):
        import torch
        if (x.device.type != "npu" or x.dtype != torch.bfloat16 or not x.is_contiguous()
                or x.ndim != 2 or x.shape[1] != 2048 or not 0 < x.shape[0] <= (2**31 - 1) // 2048):
            raise ValueError("expected contiguous BF16 NPU input [rows,2048]")
        rows = x.shape[0]
        if (weight.shape != (10, 128, 256, 16) or weight.dtype != x.dtype
                or weight.device != x.device or not weight.is_contiguous()):
            raise ValueError("expected packed BF16 QKV panels [10,128,256,16]")
        for t, dtype in ((cos, torch.float32), (sin, torch.float32), (keys, x.dtype), (values, x.dtype)):
            if (t.device != x.device or t.dtype != dtype or not t.is_contiguous()
                    or t.ndim != 2 or t.shape[1] != 256 or t.shape[0] < rows):
                raise ValueError("invalid encoder rotary table or KV cache")
        query = torch.empty_like(x)
        code = self.launch(torch.npu.current_stream(x.device).npu_stream,
                           *(t.data_ptr() for t in (x, weight, cos, sin, query, keys, values)),
                           rows, self.tile_m, self.blocks)
        if code:
            raise RuntimeError(f"native mixed encoder projection rejected arguments: {code}")
        return query


class ActionQKV950(_Dispatch950, _NativeLibrary):
    """Project 10 or 50 actions, rotate Q/K and append K/V after the observation prefix."""

    HALF = 64

    def __init__(self, chunk=50):
        if chunk not in (10, 50):
            raise ValueError("expected 10 or 50 actions")
        self.chunk = chunk
        super().__init__()
        try:
            self.launch = (self.library.flashrt_npu_action_qkv_10 if chunk == 10
                           else self.library.flashrt_npu_action_qkv)
        except AttributeError as exc:
            raise ImportError(f"Rebuild {self.library._name} with {self.build_script}") from exc
        self.launch.argtypes = [C.c_void_p] * 8 + [C.c_int]
        self.launch.restype = C.c_int

    def __call__(self, x, packed, cos, sin, keys, values, prefix):
        import torch
        if (x.shape != (self.chunk, 1024) or x.device.type != "npu"
                or x.dtype != torch.bfloat16 or not x.is_contiguous()):
            raise ValueError(f"expected contiguous BF16 NPU input [{self.chunk},1024]")
        groups = (128 + self.HALF - 1) // self.HALF
        if (packed.shape != (10 * groups, 64, 2 * self.HALF, 16) or packed.device != x.device
                or packed.dtype != x.dtype or not packed.is_contiguous()):
            raise ValueError("expected packed BF16 action QKV weights on the input device")
        _check_decoder_cache(cos, sin, keys, values, prefix, self.chunk, x.device)
        query = x.new_empty((self.chunk, 2048))
        rc = self.launch(torch.npu.current_stream(x.device).npu_stream,
                         *(t.data_ptr() for t in (x, packed, cos, sin, query, keys, values)), prefix)
        if rc:
            raise RuntimeError(f"action QKV launch rejected arguments ({rc})")
        return query


class ActionFA950(_Dispatch950, _NativeLibrary):
    """MQA for 10 or 50 actions, 8 query heads and one shared KV head."""

    def __init__(self, chunk=50):
        if chunk not in (10, 50):
            raise ValueError("expected 10 or 50 action rows")
        self.chunk = chunk
        suffix = "_10" if chunk == 10 else ""
        super().__init__()
        try:
            self.launch = getattr(self.library, "flashrt_npu_action_fa" + suffix)
        except AttributeError as exc:
            raise ImportError(f"Rebuild {self.library._name} with {self.build_script}") from exc
        self.launch.argtypes = [C.c_void_p] * 5 + [C.c_int]
        self.launch.restype = C.c_int
        self.launch_padded = getattr(self.library, "flashrt_npu_action_fa_padded" + suffix, None)
        if self.launch_padded is not None:
            self.launch_padded.argtypes = self.launch.argtypes
            self.launch_padded.restype = C.c_int
        self.launch_padded_valid = getattr(self.library, "flashrt_npu_action_fa_padded_valid" + suffix, None)
        if self.launch_padded_valid is not None:
            self.launch_padded_valid.argtypes = self.launch.argtypes + [C.c_void_p]
            self.launch_padded_valid.restype = C.c_int

    @staticmethod
    def supports(chunk, length):
        return ((chunk == 50 and 641 <= length <= 768)
                or (chunk == 10 and 523 <= length <= 778))

    def bind_padded(self, chunk, length, valid=None):
        """Bind graph-owned KV storage and optional live two-view prefix length."""
        launch = self.launch_padded if valid is None else self.launch_padded_valid
        if launch is None or self.chunk != chunk or not self.supports(chunk, length):
            return None
        return _PaddedActionFA950(self, length, valid)

    def __call__(self, q, k, v, *, out=None):
        return self._run(q, k, v, k.size(0), padded=False, out=out)

    def _run(self, q, k, v, length, *, padded, valid=None, out=None):
        import torch
        rows = _panel_capacity(length) if padded else length
        if (q.shape != (self.chunk, 2048) or k.shape != (rows, 256) or v.shape != k.shape
                or not self.supports(q.size(0), length) or q.device.type != "npu"
                or any(t.device != q.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
                       for t in (q, k, v))):
            expected = str(rows) if padded else ("523..778" if self.chunk == 10 else "641..768")
            raise ValueError(f"expected contiguous BF16 NPU Q [{self.chunk},2048], K/V [{expected},256]")
        if out is None:
            out = torch.empty_like(q)
        else:
            if (out.shape != q.shape or out.device != q.device or out.dtype != q.dtype
                    or not out.is_contiguous()):
                raise ValueError("action attention output must match Q shape, device and dtype "
                                 "and be contiguous")
            # Each launch reads its inputs while writing the caller's contiguous slice.
            start = out.data_ptr()
            end = start + out.nbytes
            for t in (q, k, v, valid):
                if t is not None and t.data_ptr() < end and start < t.data_ptr() + t.nbytes:
                    raise ValueError("action attention output must not overlap inputs")
        launch = self.launch_padded if padded else self.launch
        extra = ()
        if valid is not None:
            launch = self.launch_padded_valid
            extra = (prefix_length_ptr(valid, q.device),)
        rc = launch(torch.npu.current_stream(q.device).npu_stream,
                    *(t.data_ptr() for t in (q, k, v, out)), length, *extra)
        if rc:
            raise RuntimeError(f"action attention launch rejected arguments ({rc})")
        return out


def _panel_capacity(length):
    return (length + 127) // 128 * 128


@dataclass(frozen=True)
class _PaddedActionFA950:
    kernel: ActionFA950
    length: int
    valid: object = None

    @property
    def capacity(self):
        return _panel_capacity(self.length)

    def __call__(self, q, k, v, *, out=None):
        return self.kernel._run(q, k, v, self.length, padded=True, valid=self.valid, out=out)


class ActionGU950(_Dispatch950, _NativeLibrary):
    """Project action tokens and apply tanh GeGLU on the paired Vector cores."""

    chunk = 50

    def __init__(self, chunk=50):
        if chunk not in (10, 50):
            raise ValueError("expected 10 or 50 actions")
        self.chunk = chunk
        super().__init__()
        try:
            self.launch = (self.library.flashrt_npu_action_gu_10 if chunk == 10
                           else self.library.flashrt_npu_action_gu)
        except AttributeError as exc:
            raise ImportError(f"Rebuild {self.library._name} with {self.build_script}") from exc
        self.launch.argtypes = [C.c_void_p] * 4
        self.launch.restype = C.c_int

    def __call__(self, x, packed):
        import torch
        if (x.shape != (self.chunk, 1024) or x.device.type != "npu"
                or x.dtype != torch.bfloat16 or not x.is_contiguous()):
            raise ValueError(f"expected contiguous BF16 NPU input [{self.chunk},1024]")
        if (packed.shape != (32, 2, 64, 128, 16) or packed.device != x.device
                or packed.dtype != x.dtype or not packed.is_contiguous()):
            raise ValueError("expected packed BF16 action Gate/Up weights on the input device")
        out = x.new_empty((self.chunk, 4096))
        rc = self.launch(torch.npu.current_stream(x.device).npu_stream,
                         x.data_ptr(), packed.data_ptr(), out.data_ptr())
        if rc:
            raise RuntimeError(f"action Gate/Up launch rejected arguments ({rc})")
        return out


class ActionAdaGU950(_Dispatch950, _NativeLibrary):
    """Update the FP32 residual and run the action MLP through GeGLU."""

    chunk = 50

    def __init__(self, chunk=50):
        if chunk not in (10, 50):
            raise ValueError("expected 10 or 50 actions")
        self.chunk = chunk
        super().__init__()
        try:
            self.launch = (self.library.flashrt_npu_action_ada_gu_10 if chunk == 10
                           else self.library.flashrt_npu_action_ada_gu)
        except AttributeError as exc:
            raise ImportError(f"Rebuild {self.library._name} with {self.build_script}") from exc
        self.launch.argtypes = [C.c_void_p] * 10
        self.launch.restype = C.c_int

    def __call__(self, residual, branch, gate, gamma, shift, packed):
        import torch
        if (residual.shape != (self.chunk, 1024) or residual.device.type != "npu"
                or residual.dtype != torch.float32 or not residual.is_contiguous()):
            raise ValueError(f"expected contiguous FP32 NPU residual [{self.chunk},1024]")
        for name, t, dtype, shape in (
            ("branch", branch, torch.bfloat16, residual.shape),
            ("gate", gate, torch.bfloat16, (1024,)),
            ("gamma", gamma, torch.bfloat16, (1024,)),
            ("shift", shift, torch.float32, (1024,)),
            ("packed", packed, torch.bfloat16, (32, 2, 64, 128, 16)),
        ):
            if (t is None or t.shape != shape or t.device != residual.device
                    or t.dtype != dtype or not t.is_contiguous()):
                raise ValueError(f"invalid action AdaRMS + Gate/Up {name}")
        # Per-launch scratch can be recycled on the same stream after this kernel.
        norm = torch.empty_like(residual, dtype=torch.bfloat16)
        updated = torch.empty_like(residual)
        hidden = branch.new_empty((self.chunk, 4096))
        args = (residual, branch, gate, gamma, shift, packed, norm, updated, hidden)
        rc = self.launch(torch.npu.current_stream(residual.device).npu_stream,
                         *(t.data_ptr() for t in args))
        if rc:
            raise RuntimeError(f"action AdaRMS + Gate/Up launch rejected arguments ({rc})")
        return hidden, updated


class ActionOut950(_Dispatch950, _NativeLibrary):
    """Fixed attention output projection for 10 or 50 actions on 950DT."""

    N = 32

    def __init__(self, chunk=50):
        if chunk not in (10, 50):
            raise ValueError("expected 10 or 50 actions")
        self.chunk = chunk
        super().__init__()
        try:
            self.launch = (self.library.flashrt_npu_action_out_10 if chunk == 10
                           else self.library.flashrt_npu_action_out)
        except AttributeError as exc:
            raise ImportError(f"Rebuild {self.library._name} with {self.build_script}") from exc
        self.launch.argtypes = [C.c_void_p] * 4
        self.launch.restype = C.c_int

    def __call__(self, x, packed):
        import torch
        if (x.shape != (self.chunk, 2048) or x.device.type != "npu"
                or x.dtype != torch.bfloat16 or not x.is_contiguous()):
            raise ValueError(f"expected contiguous BF16 NPU input [{self.chunk},2048]")
        if (packed.shape != (1024 // self.N, 128, self.N, 16)
                or packed.device != x.device or packed.dtype != x.dtype or not packed.is_contiguous()):
            raise ValueError("expected packed BF16 action O weights on the input device")
        out = x.new_empty((self.chunk, 1024))
        rc = self.launch(torch.npu.current_stream(x.device).npu_stream, x.data_ptr(),
                         packed.data_ptr(), out.data_ptr())
        if rc:
            raise RuntimeError(f"action O launch rejected arguments ({rc})")
        return out


class ActionDown950(_Dispatch950, _NativeLibrary):
    """Action projection with eight ordered FP32 partial sums."""

    chunk = 50

    def __init__(self, chunk=50):
        if chunk not in (10, 50):
            raise ValueError("expected 10 or 50 actions")
        self.chunk = chunk
        super().__init__()
        try:
            self.launch = (self.library.flashrt_npu_action_down_10 if chunk == 10
                           else self.library.flashrt_npu_action_down)
        except AttributeError as exc:
            raise ImportError(f"Rebuild {self.library._name} with {self.build_script}") from exc
        self.launch.argtypes = [C.c_void_p] * 5
        self.launch.restype = C.c_int

    def __call__(self, x, packed):
        import torch
        if (x.shape != (self.chunk, 4096) or x.device.type != "npu"
                or x.dtype != torch.bfloat16 or not x.is_contiguous()):
            raise ValueError(f"expected contiguous BF16 NPU input [{self.chunk},4096]")
        if (packed.shape != (4, 256, 256, 16) or packed.device != x.device
                or packed.dtype != x.dtype or not packed.is_contiguous()):
            raise ValueError("expected packed BF16 action Down weights on the input device")
        # Temporary storage belongs to the capture pool and can be reused
        # by subsequent launches on this stream. No shared mutable scratch.
        out = x.new_empty((self.chunk, 1024))
        partial = x.new_empty((8, self.chunk, 1024), dtype=torch.float32)
        rc = self.launch(torch.npu.current_stream(x.device).npu_stream, x.data_ptr(),
                         packed.data_ptr(), partial.data_ptr(), out.data_ptr())
        if rc:
            raise RuntimeError(f"action Down launch rejected arguments ({rc})")
        return out


def check_encoder_gu(x, weight):
    import torch
    if (x.ndim != 2 or x.shape[1] != 2048 or not 0 < x.shape[0] <= (2**31 - 1) // 16384
            or x.device.type != "npu" or x.dtype != torch.bfloat16 or not x.is_contiguous()):
        raise ValueError("expected contiguous BF16 NPU input [rows,2048]")
    if (weight.shape != (64, 2, 128, 256, 16) or weight.device != x.device
            or weight.dtype != x.dtype or not weight.is_contiguous()):
        raise ValueError("expected contiguous packed Gate/Up weights on the input device")


class EncoderGU950(_Dispatch950, _NativeLibrary):
    """Fused BF16 Gate/Up projections, tanh GELU and elementwise product."""

    def __init__(self):
        super().__init__()
        try:
            self.launch = self.library.flashrt_npu_encoder_mlp
        except AttributeError as exc:
            raise ImportError(f"Rebuild {self.library._name} with {self.build_script}") from exc
        self.launch.argtypes = [C.c_void_p] * 4 + [C.c_int]
        self.launch.restype = C.c_int

    def __call__(self, x, weight):
        import torch
        check_encoder_gu(x, weight)
        out = x.new_empty((x.shape[0], 16384))
        rc = self.launch(torch.npu.current_stream(x.device).npu_stream, x.data_ptr(),
                         weight.data_ptr(), out.data_ptr(), x.shape[0])
        if rc:
            raise RuntimeError(f"mixed Gate/Up launch rejected arguments ({rc})")
        return out


class EncoderNorm950(_Dispatch950, _NativeLibrary):
    """Pre-attention RMSNorm without the unused inverse RMS output."""

    def __init__(self):
        super().__init__()
        try:
            self.launch = self.library.flashrt_npu_encoder_norm
        except AttributeError as exc:
            raise ImportError(f"Rebuild {self.library._name} with {self.build_script}") from exc
        self.launch.argtypes = [C.c_void_p] * 4 + [C.c_int]
        self.launch.restype = C.c_int

    def __call__(self, x, gamma):
        import torch
        if (x.ndim != 2 or x.shape[1] != 2048 or x.device.type != "npu"
                or x.dtype != torch.bfloat16 or not x.is_contiguous()
                or gamma.shape != (2048,) or gamma.device != x.device
                or gamma.dtype != x.dtype or not gamma.is_contiguous()):
            raise ValueError("expected contiguous BF16 NPU inputs [rows,2048] and [2048]")
        if not 513 <= x.shape[0] <= 1024:
            import torch_npu
            return torch_npu.npu_rms_norm(x, gamma, 1e-6)[0]
        out = torch.empty_like(x)
        if self.launch(torch.npu.current_stream(x.device).npu_stream, x.data_ptr(),
                       gamma.data_ptr(), out.data_ptr(), x.shape[0]):
            raise RuntimeError("encoder RMSNorm launch rejected arguments")
        return out


class EncoderOut950(_Dispatch950, _NativeLibrary):
    """Gemma attention output projection, BF16 residual and RMSNorm."""

    N = 256

    @staticmethod
    def supports_rows(rows):
        return 513 <= rows <= 1024

    def __init__(self):
        super().__init__()
        try:
            self.launch = self.library.flashrt_npu_encoder_out
        except AttributeError as exc:
            raise ImportError(f"Rebuild {self.library._name} with {self.build_script}") from exc
        self.launch.argtypes = [C.c_void_p] * 8 + [C.c_int]
        self.launch.restype = C.c_int

    def __call__(self, x, packed, residual, gamma):
        import torch
        if (x.ndim != 2 or x.shape[1] != 2048 or not self.supports_rows(x.shape[0])
                or x.device.type != "npu" or x.dtype != torch.bfloat16 or not x.is_contiguous()):
            raise ValueError("expected contiguous BF16 NPU input [rows,2048]")
        for name, tensor, shape in (
            ("packed weight", packed, (2048 // self.N, 128, self.N, 16)),
            ("residual", residual, x.shape),
            ("gamma", gamma, (2048,)),
        ):
            if (tensor is None or tensor.shape != shape or tensor.device != x.device
                    or tensor.dtype != x.dtype or not tensor.is_contiguous()):
                raise ValueError(f"invalid encoder O {name}")
        tmp, norm, updated = (torch.empty_like(x) for _ in range(3))
        args = (x, packed, residual, gamma, tmp, norm, updated)
        rc = self.launch(torch.npu.current_stream(x.device).npu_stream,
                         *(t.data_ptr() for t in args), x.shape[0])
        if rc:
            raise RuntimeError(f"encoder O launch rejected arguments ({rc})")
        return norm, updated


class EncoderDown950(_Dispatch950, _NativeLibrary):
    """Gemma BF16 Down projection and residual addition for a dynamic prefix."""

    N = 256

    @staticmethod
    def supports_rows(rows):
        # Outside this range CANN can change reduction order or run faster.
        return 513 <= rows <= 1024

    def __init__(self):
        super().__init__()
        try:
            self.launch = self.library.flashrt_npu_encoder_down
        except AttributeError as exc:
            raise ImportError(f"Rebuild {self.library._name} with {self.build_script}") from exc
        self.launch.argtypes = [C.c_void_p] * 5 + [C.c_int]
        self.launch.restype = C.c_int

    def __call__(self, x, packed, residual):
        import torch
        if (x.ndim != 2 or x.shape[1] != 16384 or not self.supports_rows(x.shape[0])
                or x.device.type != "npu" or x.dtype != torch.bfloat16 or not x.is_contiguous()):
            raise ValueError("expected contiguous BF16 NPU input [rows,16384]")
        for name, tensor, shape in (
            ("packed weight", packed, (2048 // self.N, 1024, self.N, 16)),
            ("residual", residual, (x.shape[0], 2048)),
        ):
            if (tensor.shape != shape or tensor.device != x.device
                    or tensor.dtype != x.dtype or not tensor.is_contiguous()):
                raise ValueError(f"invalid encoder Down {name}")
        out = torch.empty_like(residual)
        rc = self.launch(torch.npu.current_stream(x.device).npu_stream, x.data_ptr(),
                         packed.data_ptr(), residual.data_ptr(), out.data_ptr(), x.shape[0])
        if rc:
            raise RuntimeError(f"encoder Down launch rejected arguments ({rc})")
        return out


class GatedAdaRms(_NativeLibrary):
    """FP32 residual, BF16-rounded gated update, and shifted AdaRMS output."""
    def __init__(self):
        super().__init__()
        try:
            self.launch = self.library.flashrt_npu_gated_ada
        except AttributeError as exc:
            raise ImportError(
                f"{self.library._name} lacks flashrt_npu_gated_ada. "
                f"Rebuild with {self.build_script}."
            ) from exc
        self.launch.argtypes = [C.c_void_p] * 8 + [C.c_int] * 2
        self.launch.restype = C.c_int

    def __call__(self, residual, branch, gate, gamma, shift):
        import torch
        if (residual.dtype != torch.float32 or residual.ndim != 2
                or residual.shape[1] != 1024 or not residual.is_contiguous()
                or residual.device.type != "npu"):
            raise ValueError("gated AdaRMS requires a contiguous FP32 NPU (rows,1024) residual")
        tensors = [(gamma, torch.bfloat16, (1024,)), (shift, torch.float32, (1024,))]
        if branch is not None:
            tensors += [(branch, torch.bfloat16, residual.shape), (gate, torch.bfloat16, (1024,))]
        for tensor, dtype, shape in tensors:
            if (tensor is None or tensor.dtype != dtype or tensor.shape != shape
                    or tensor.device != residual.device or not tensor.is_contiguous()):
                raise ValueError("invalid gated AdaRMS input or style")
        norm = torch.empty_like(residual, dtype=torch.bfloat16)
        updated = torch.empty_like(residual) if branch is not None else residual
        code = self.launch(torch.npu.current_stream(residual.device).npu_stream,
            residual.data_ptr(), branch.data_ptr() if branch is not None else None,
            gate.data_ptr() if gate is not None else None, gamma.data_ptr(), shift.data_ptr(),
            norm.data_ptr(), updated.data_ptr(), residual.shape[0], int(branch is not None))
        if code:
            raise RuntimeError(f"native gated AdaRMS rejected arguments: {code}")
        return norm, updated


class GatedAdaRms950(_Dispatch950, GatedAdaRms):
    """950DT implementation of the same gated AdaRMS tensor contract."""


class GeluMulQuant(_NativeLibrary):
    """Tanh GELU, BF16-rounded product, then frozen row quantization."""
    def __init__(self):
        super().__init__()
        self.launch = self.library.flashrt_npu_gelu_mul_quant
        self.launch.argtypes = [C.c_void_p] * 5 + [C.c_int] * 2
        self.launch.restype = C.c_int

    def __call__(self, gate, up, inverse_scales):
        import torch
        if (gate.ndim != 2 or gate.dtype != torch.bfloat16 or gate.device.type != "npu"
                or not gate.is_contiguous() or gate.shape[1] % 32):
            raise ValueError("GELU quantization requires a contiguous BF16 NPU matrix")
        if (up.shape != gate.shape or up.dtype != gate.dtype or up.device != gate.device
                or not up.is_contiguous()):
            raise ValueError("gate and up matrices must have identical layout")
        if (inverse_scales.shape != (gate.shape[0],) or inverse_scales.dtype != torch.float32
                or inverse_scales.device != gate.device or not inverse_scales.is_contiguous()):
            raise ValueError("GELU quantization requires contiguous FP32 row scales")
        out = torch.empty_like(gate, dtype=torch.int8)
        code = self.launch(torch.npu.current_stream(gate.device).npu_stream,
            gate.data_ptr(), up.data_ptr(), inverse_scales.data_ptr(), out.data_ptr(),
            gate.shape[0], gate.shape[1])
        if code:
            raise RuntimeError(f"native GELU quantization rejected arguments: {code}")
        return out


class RmsRowQuant(_NativeLibrary):
    """Optional BF16 residual addition, RMS normalization and static INT8."""
    def __init__(self):
        super().__init__()
        self.launch = self.library.flashrt_npu_rms_row_quant
        self.launch.argtypes = [C.c_void_p] * 7 + [C.c_int] * 2
        self.launch.restype = C.c_int

    def __call__(self, x, other, gamma, inverse_scales):
        import torch
        if (x.ndim != 2 or x.shape[1] != 2048 or x.dtype != torch.bfloat16
                or x.device.type != "npu" or not x.is_contiguous()):
            raise ValueError("RMS quantization requires a contiguous BF16 NPU (rows,2048) matrix")
        tensors = [(gamma, torch.bfloat16, (2048,)),
                   (inverse_scales, torch.float32, (x.shape[0],))]
        if other is not None:
            tensors.append((other, x.dtype, x.shape))
        for tensor, dtype, shape in tensors:
            if (tensor.dtype != dtype or tensor.shape != shape or tensor.device != x.device
                    or not tensor.is_contiguous()):
                raise ValueError("invalid RMS quantization operand or row scales")
        quantized = torch.empty_like(x, dtype=torch.int8)
        residual = torch.empty_like(x) if other is not None else x
        code = self.launch(torch.npu.current_stream(x.device).npu_stream,
            x.data_ptr(), other.data_ptr() if other is not None else None,
            gamma.data_ptr(), inverse_scales.data_ptr(), quantized.data_ptr(),
            residual.data_ptr(), x.shape[0], int(other is not None))
        if code:
            raise RuntimeError(f"native RMS quantization rejected arguments: {code}")
        return quantized, residual


class EncoderRope(_NativeLibrary):
    """FP32 Q/K rotation; tables must repeat their first 128 columns."""
    def __init__(self):
        super().__init__()
        self.launch = self.library.flashrt_npu_encoder_rope
        self.launch.argtypes = [C.c_void_p] * 7 + [C.c_int]
        self.launch.restype = C.c_int

    def __call__(self, q, k, cos, sin):
        import torch
        if (q.ndim != 2 or q.shape[1] != 2048 or q.dtype != torch.bfloat16
                or q.device.type != "npu" or not q.is_contiguous()):
            raise ValueError("encoder RoPE requires a contiguous BF16 NPU (rows,2048) query")
        if (k.shape != (q.shape[0], 256) or k.dtype != q.dtype or k.device != q.device
                or not k.is_contiguous()):
            raise ValueError("encoder RoPE requires a matching contiguous (rows,256) key")
        if (cos.ndim != 2 or cos.shape[1] != 256 or cos.shape[0] < q.shape[0]
                or sin.shape != cos.shape):
            raise ValueError("encoder RoPE tables must cover every query row")
        for table in (cos, sin):
            if (table.dtype != torch.float32 or table.device != q.device
                    or not table.is_contiguous()):
                raise ValueError("encoder RoPE requires contiguous FP32 device tables")
        qo, ko = torch.empty_like(q), torch.empty_like(k)
        code = self.launch(torch.npu.current_stream(q.device).npu_stream,
            q.data_ptr(), k.data_ptr(), cos.data_ptr(), sin.data_ptr(),
            qo.data_ptr(), ko.data_ptr(), q.shape[0])
        if code:
            raise RuntimeError(f"native encoder RoPE rejected arguments: {code}")
        return qo, ko


class EulerUpdate(_NativeLibrary):
    """Promote BF16 velocity, then multiply and subtract separately in FP32."""
    def __init__(self):
        super().__init__()
        self.launch = self.library.flashrt_npu_euler_update
        self.launch.argtypes = [C.c_void_p] * 4 + [C.c_int, C.c_float]
        self.launch.restype = C.c_int

    def __call__(self, x, velocity, dt):
        import torch
        if (x.ndim != 2 or x.shape[1] != 32 or x.dtype != torch.float32
                or x.device.type != "npu" or not x.is_contiguous()):
            raise ValueError("Euler update requires contiguous FP32 NPU (rows,32) actions")
        if (velocity.shape != x.shape or velocity.dtype != torch.bfloat16
                or velocity.device != x.device or not velocity.is_contiguous()):
            raise ValueError("Euler update requires matching BF16 velocity")
        if not 0.0 < dt <= 1.0:
            raise ValueError("Euler step must be finite and in (0,1]")
        out = torch.empty_like(x)
        code = self.launch(torch.npu.current_stream(x.device).npu_stream,
            x.data_ptr(), velocity.data_ptr(), out.data_ptr(), x.numel(), dt)
        if code:
            raise RuntimeError(f"native Euler update rejected arguments: {code}")
        return out


@dataclass(init=False)
class ImagePatches(_NativeLibrary):
    """Gather uint8 HWC images into exactly normalized FP32 patch tokens.

    Tensor fields are explicit graph dependencies. Their snapshot survives
    replacement of the builder or its setup constants after capture.
    """
    indices: object
    lut: object

    def __init__(self):
        import torch
        super().__init__()
        self.launch = self.library.flashrt_npu_image_patches
        self.launch.argtypes = [C.c_void_p] * 5 + [C.c_int]
        self.launch.restype = C.c_int
        # Preserve the existing divide/subtract/BF16/FP32 sequence for every
        # possible byte. Reciprocal multiplication changes some BF16 values.
        self.lut = (torch.arange(256, device="npu", dtype=torch.float32)
                    / 127.5 - 1.0).to(torch.bfloat16).float()
        offsets = [((i // 14 % 14) * 64 + (i % 14) * 3 + i // 196) * 4
                   for i in range(588)] + [0] * 20
        self.indices = torch.tensor(offsets, device=self.lut.device, dtype=torch.int32)

    def __call__(self, raw):
        import torch
        if (raw.dtype != torch.uint8 or raw.ndim != 4
                or tuple(raw.shape[1:]) != (224, 224, 3)
                or not 1 <= raw.shape[0] <= 3 or not raw.is_contiguous()
                or raw.device.type != "npu" or raw.device != self.lut.device):
            raise ValueError("image patches require contiguous NPU uint8 (views,224,224,3) input")
        for value, dtype, shape in ((self.lut, torch.float32, (256,)),
                                     (self.indices, torch.int32, (608,))):
            if (value.dtype != dtype or value.shape != shape
                    or value.device != raw.device or not value.is_contiguous()):
                raise ValueError("invalid image patch lookup tables")
        out = torch.empty((raw.shape[0], 256, 588), device=raw.device, dtype=torch.float32)
        code = self.launch(torch.npu.current_stream(raw.device).npu_stream,
                           raw.data_ptr(), self.indices.data_ptr(), self.lut.data_ptr(),
                           out.data_ptr(), raw.shape[0])
        if code:
            raise RuntimeError(f"native image patches rejected arguments: {code}")
        return out
