"""Bidirectional attention for the vision, prefix and action stages."""
import ctypes as C
import os
from dataclasses import dataclass
from functools import partial

import torch

from flash_rt.npu.core.native_kernels import _Dispatch950, _NativeLibrary, prefix_length_ptr
from .pipeline import DEC_HD, DEC_NH, DEC_NKV, ENC_HD, ENC_NH, ENC_NKV, VIS_HD, VIS_NH

# The attention kernel's key tile. One L0B slot has to be exactly half the
# buffer for a K split to accumulate, which at BF16 and HD 256 fixes it at 64.
_KEY_TILE = 64


def transposed_attention_enabled() -> bool:
    """The transposed cache is the default; the environment turns it off so a
    control arm can run the vendor operator through the same harness."""
    return os.environ.get("FLASHRT_NPU_TRANSPOSED_ATTENTION", "1") != "0"


def fused_infer_attention(q, k, v, nh: int, nkv: int, scale=None, *, atten_mask=None):
    """Ascend950DT BF16 bidirectional attention over contiguous K/V."""
    import torch_npu

    if scale is None:
        scale = (q.shape[-1] // nh) ** -0.5
    out, _ = torch_npu.npu_fused_infer_attention_score_v2(
        q.reshape(-1, q.shape[-2], q.shape[-1]),
        k.reshape(-1, k.shape[-2], k.shape[-1]),
        v.reshape(-1, v.shape[-2], v.shape[-1]),
        num_query_heads=nh, num_key_value_heads=nkv, softmax_scale=scale,
        input_layout="BSH", sparse_mode=0, atten_mask=atten_mask)
    return out.reshape(q.shape)


class PrefillFA950(_Dispatch950, _NativeLibrary):
    """Use fixed BF16 kernels for matching SigLIP and Gemma self-attention."""

    def __init__(self):
        super().__init__()
        try:
            self.vision = self.library.flashrt_npu_vision_fa
            self.prefix = self.library.flashrt_npu_prefix_fa
        except AttributeError as exc:
            raise ImportError(f"Rebuild {self.library._name} with {self.build_script}") from exc
        self.vision.argtypes = [C.c_void_p] * 5
        self.prefix.argtypes = [C.c_void_p] * 5 + [C.c_int]
        self.vision.restype = self.prefix.restype = C.c_int

        self.prefix_valid = getattr(self.library, "flashrt_npu_prefix_fa_valid", None)
        if self.prefix_valid is not None:
            self.prefix_valid.argtypes = self.prefix.argtypes + [C.c_void_p]
            self.prefix_valid.restype = C.c_int

    def bind_prefix(self, rows, valid):
        if self.prefix_valid is None or not 513 <= rows <= 768:
            return None
        return partial(self, valid=valid)

    def __call__(self, q, k, v, nh, nkv, scale=None, *, atten_mask=None, valid=None):
        if atten_mask is not None:
            if valid is not None:
                raise ValueError("cannot combine a dense attention mask and prefix length")
            return fused_infer_attention(q, k, v, nh, nkv, scale, atten_mask=atten_mask)
        # SigLIP pads each 72-wide head to 80 for Cube alignment. The scale
        # still uses 72. Keep the two cameras in separate attention batches.
        if (nh == nkv == VIS_NH and q.shape == k.shape == v.shape == (2, 256, 1280)
                and scale == VIS_HD ** -0.5):
            launch, extra = self.vision, ()
        elif (nh == ENC_NH and nkv == ENC_NKV and q.ndim == 2
              and 513 <= q.shape[0] <= 768 and q.shape[1] == ENC_NH * ENC_HD
              and k.shape == v.shape == (q.shape[0], ENC_HD)
              and (scale is None or scale == ENC_HD ** -0.5)):
            launch, extra = self.prefix, (q.shape[0],)
        else:
            if valid is not None:
                raise ValueError("fixed prefix requires supported Gemma attention shapes")
            return fused_infer_attention(q, k, v, nh, nkv, scale)
        if q.device.type != "npu" or any(
                t.device != q.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
                for t in (q, k, v)):
            if valid is not None:
                raise ValueError("fixed prefix requires contiguous BF16 NPU tensors")
            return fused_infer_attention(q, k, v, nh, nkv, scale)
        if valid is not None:
            if launch is not self.prefix or self.prefix_valid is None:
                raise ValueError("fixed prefix requires the masked Gemma kernel")
            launch, extra = self.prefix_valid, (q.shape[0], prefix_length_ptr(valid, q.device))
        out = torch.empty_like(q)
        rc = launch(torch.npu.current_stream(q.device).npu_stream,
                    *(t.data_ptr() for t in (q, k, v, out)), *extra)
        if rc:
            raise RuntimeError(f"950 prefill attention rejected launch ({rc})")
        return out


@dataclass(frozen=True)
class PagedDecoderAttention:
    table: torch.Tensor
    total: int
    queries: int
    block_size: int
    capacity: int

    @classmethod
    def create(cls, total, queries, device="npu", block_size=128):
        if total <= 0 or queries <= 0 or block_size <= 0 or block_size % 16:
            raise ValueError("invalid decoder page geometry")
        pages = (total + block_size - 1) // block_size
        # Each action query sees the same current-frame prefix and suffix.
        table = torch.arange(pages, device=device, dtype=torch.int32).expand(
            queries, -1).contiguous()
        # CANN requires storage capacity for the sum of per-batch page counts,
        # even though every query's table points to the same first pages.
        return cls(table, total, queries, block_size, queries * pages * block_size)

    def __call__(self, q, k, v):
        import torch_npu
        # Every action query attends to the same bidirectional KV rows. Pair
        # queries as additional heads without moving data or changing softmax's
        # reduction domain. This geometry is tuned for the ten-action replay;
        # other chunk sizes retain their original scheduling.
        batch = self.queries // 2 if self.queries == 10 else self.queries
        heads = self.queries * DEC_NH // batch
        return torch_npu.npu_incre_flash_attention(
            q.reshape(batch, heads, 1, DEC_HD),
            k.reshape(-1, DEC_NKV, self.block_size, DEC_HD),
            v.reshape(-1, DEC_NKV, self.block_size, DEC_HD),
            num_heads=heads, num_key_value_heads=DEC_NKV,
            input_layout="BNSD", scale_value=DEC_HD ** -0.5,
            block_table=self.table[:batch], block_size=self.block_size,
            actual_seq_lengths=[self.total] * batch,
            inner_precise=0).reshape(self.queries, DEC_NH * DEC_HD)


@dataclass(frozen=True)
class TransposedDecoderAttention:
    """Decode attention over a cache that keeps the values transposed.

    A raw ``Mmad`` B operand wants its GM source in ``(N, K)`` form -- measured,
    not assumed. For ``S = Q * K^T`` the cache already holds K that way; for
    ``O = P * V`` it means V as ``(HD, KV)``, which the row-major cache does
    not hold and which no transposing load was made to produce. Keeping the
    transpose in the cache instead makes both attention GEMMs the same code
    path as the decoder GEMM, with nothing to convert on either operand.

    The transpose is stored in fractal NZ, so a sixteen-position block is 8 KB
    of contiguous bytes and the value tile for a key block is a plain copy.
    That is also why the action suffix leads this cache and the encoder prefix
    starts at ``column``: a denoise step rewrites the suffix on every layer,
    and writing part of a fractal block while other cores hold the rest of it
    is not safe. The prefix is not a multiple of sixteen rows, so a suffix
    placed after it would straddle two blocks; placed first it takes block zero
    whole. Attention does not care in what order the keys arrive.

    The gap between the suffix and ``column``, and the tail past ``end``, are
    padding. Both cache halves are zero there, so those columns score zero,
    take a finite share of the softmax and multiply a zero value column. The
    row max and the row sum are taken over the two live ranges only.
    """

    prefix: int
    chunk: int
    column: int
    end: int
    kvp: int
    mq: int
    scores: torch.Tensor
    probs: torch.Tensor
    ctx: torch.Tensor
    out: torch.Tensor
    launch: object
    transposed: bool = True

    @classmethod
    def create(cls, prefix_len, chunk, device="npu"):
        if prefix_len <= 0 or chunk <= 0 or chunk > 16:
            raise ValueError("invalid decode attention geometry")
        column = (chunk + 15) // 16 * 16
        end = column + prefix_len
        kvp = (end + _KEY_TILE - 1) // _KEY_TILE * _KEY_TILE
        mq = chunk * DEC_NH
        if mq % 16:
            raise ValueError("the query rows must fill whole 16-row fractal blocks")
        from flash_rt.npu.core.decode_attention import DecodeAttentionLibrary
        # Scratch is setup-owned: a replay only launches.
        return cls(prefix_len, chunk, column, end, kvp, mq,
                   torch.zeros(mq, kvp, dtype=torch.float32, device=device),
                   torch.zeros(mq, kvp, dtype=torch.bfloat16, device=device),
                   torch.zeros(mq, DEC_HD, dtype=torch.float32, device=device),
                   torch.zeros(mq, DEC_HD, dtype=torch.bfloat16, device=device),
                   DecodeAttentionLibrary().launch)

    def __call__(self, q, k, v):
        # The stream handle has to be read inside the capture: one taken before
        # it belongs to a stream the replay does not run on.
        code = self.launch(
            torch.npu.current_stream(q.device).npu_stream,
            q.data_ptr(), k.data_ptr(), v.data_ptr(), self.out.data_ptr(),
            self.scores.data_ptr(), self.probs.data_ptr(), self.ctx.data_ptr(),
            self.mq, self.chunk, self.column, self.end, self.kvp,
            float(DEC_HD ** -0.5))
        if code:
            raise RuntimeError(f"native decode attention rejected arguments: {code}")
        return self.out.reshape(self.chunk, DEC_NH * DEC_HD)
