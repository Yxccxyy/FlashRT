"""Two-view SigLIP capture on 950DT. Attention keeps the original BSH contract."""
import ctypes as C

import torch
import torch.nn.functional as F

from flash_rt.npu.core.native_kernels import _Dispatch950, _NativeLibrary
from .pipeline import _VP, _MP, VIS_L, VIS_NH, VIS_HD, VIS_H

ROWS, WIDTH, ATTENTION, HIDDEN = 512, 1152, 1280, 4352
QKV_TILE, RESIDUAL_TILE, FC1_TILE, PROJECT_TILE = 160, 144, 272, 256


def pack(weight, bias, tile):
    n, k = weight.shape
    if (weight.dtype != torch.bfloat16 or n % tile or k % 16 or bias.shape != (n,)
            or weight.device != bias.device or bias.dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError("expected aligned SigLIP BF16 matrix and matching bias")
    panels = weight.reshape(n // tile, tile, k // 16, 16).transpose(1, 2).contiguous()
    return panels, bias.float().contiguous()


def unpack(pair):
    panels, bias = pair
    return panels.transpose(1, 2).reshape(bias.numel(), -1).contiguous(), bias


def _check(tensor, shape, device, dtype=torch.bfloat16):
    if (tensor.shape != shape or tensor.device != device or tensor.dtype != dtype
            or not tensor.is_contiguous()):
        raise ValueError(f"expected contiguous {dtype} {shape} on {device}")


def _check_pair(pair, n, k, tile, device):
    _check(pair[0], (n // tile, k // 16, tile, 16), device)
    _check(pair[1], (n,), device, torch.float32)


class Vision950(_Dispatch950, _NativeLibrary):
    def __init__(self):
        super().__init__()
        self.bind(self.library)

    def bind(self, library):
        for op, pointers, ints in (("norm", 4, 0), ("qkv", 4, 0), ("fc1", 4, 0),
                                   ("residual", 9, 1), ("project", 5, 1)):
            try:
                fn = getattr(library, "flashrt_npu_vision_" + op)
            except AttributeError as exc:
                raise ImportError(f"Rebuild {library._name} with {self.build_script}") from exc
            fn.argtypes = [C.c_void_p] * (1 + pointers) + [C.c_int] * ints
            fn.restype = C.c_int
            setattr(self, "_launch_" + op, fn)

    @staticmethod
    def _run(fn, *tensors, extra=()):
        device = tensors[0].device
        if device.type != "npu":
            raise ValueError("expected NPU SigLIP input")
        rc = fn(torch.npu.current_stream(device).npu_stream,
                *(t.data_ptr() for t in tensors), *extra)
        if rc:
            raise RuntimeError(f"{fn.__name__} rejected launch ({rc})")

    def norm(self, x, params):
        _check(x, (ROWS, WIDTH), x.device)
        for t in params:
            _check(t, (WIDTH,), x.device)
        y = torch.empty_like(x)
        self._run(self._launch_norm, x, *params, y)
        return y

    def qkv(self, x, pair):
        _check(x, (ROWS, WIDTH), x.device)
        _check_pair(pair, 3 * ATTENTION, WIDTH, QKV_TILE, x.device)
        y = x.new_empty((3, 2, 256, ATTENTION))
        self._run(self._launch_qkv, x, *pair, y)
        return y.unbind()

    def fc1(self, x, pair):
        _check(x, (ROWS, WIDTH), x.device)
        _check_pair(pair, HIDDEN, WIDTH, FC1_TILE, x.device)
        y = x.new_empty((ROWS, HIDDEN))
        self._run(self._launch_fc1, x, *pair, y)
        return y

    def residual(self, x, pair, skip, params):
        k = x.shape[-1]
        if k not in (ATTENTION, HIDDEN):
            raise ValueError("unexpected vision residual projection depth")
        _check(x, (ROWS, k), x.device)
        _check_pair(pair, WIDTH, k, RESIDUAL_TILE, x.device)
        _check(skip, (ROWS, WIDTH), x.device)
        for t in params:
            _check(t, (WIDTH,), x.device)
        tmp = (x.new_empty((3, ROWS, WIDTH), dtype=torch.float32)
               if k == HIDDEN else torch.empty_like(skip))
        updated, y = torch.empty_like(skip), torch.empty_like(skip)
        self._run(self._launch_residual, x, *pair, skip, *params, tmp, updated, y, extra=(k,))
        return updated, y

    def project(self, x, pair, lang):
        _check(x, (ROWS, WIDTH), x.device)
        _check_pair(pair, 2048, WIDTH, PROJECT_TILE, x.device)
        if lang is None:
            lang = x.new_empty((0, 2048))
        _check(lang, (len(lang), 2048), x.device)
        if len(lang) > 2**31 // 2048 - ROWS:
            raise ValueError("vision prefix is too long")
        y = x.new_empty((ROWS + len(lang), 2048))
        self._run(self._launch_project, x, *pair, lang, y, extra=(len(lang),))
        return y


def _layer(i):
    return f"{_VP}.encoder.layers.{i}"


def _norm_after(i):
    return _layer(i + 1) + ".layer_norm1" if i + 1 < VIS_L else _VP + ".post_layernorm"


class VisionTower:
    def __init__(self, weights, kernel):
        self.kernel = kernel

        def take(name):
            return weights.pop(name + ".weight"), weights.pop(name + ".bias")

        self.initial = take(_layer(0) + ".layer_norm1")
        self.layers = []
        for i in range(VIS_L):
            p = _layer(i)
            parts = [take(f"{p}.self_attn.{q}_proj") for q in "qkv"]
            qkv = pack(*(torch.cat(ts) for ts in zip(*parts)), QKV_TILE)
            out = pack(*take(p + ".self_attn.out_proj"), RESIDUAL_TILE)
            w, b = take(p + ".mlp.fc1")
            pad = HIDDEN - VIS_H
            fc1 = pack(F.pad(w, (0, 0, 0, pad)), F.pad(b, (0, pad)), FC1_TILE)
            w, b = take(p + ".mlp.fc2")
            fc2 = pack(F.pad(w, (0, pad)), b, RESIDUAL_TILE)
            self.layers.append((qkv, out, take(p + ".layer_norm2"), fc1, fc2, take(_norm_after(i))))
        self.projector = pack(*take(_MP), PROJECT_TILE)

    def __call__(self, patches, attention, lang):
        x = patches.reshape(ROWS, WIDTH)
        xn = self.kernel.norm(x, self.initial)
        for qkv, out, ln2, fc1, fc2, next_norm in self.layers:
            q, k, v = self.kernel.qkv(xn, qkv)
            o = attention(q, k, v, VIS_NH, VIS_NH, scale=VIS_HD ** -0.5)
            x, xn = self.kernel.residual(o.reshape(ROWS, ATTENTION), out, x, ln2)
            h = self.kernel.fc1(xn, fc1)
            x, xn = self.kernel.residual(h, fc2, x, next_norm)
        return self.kernel.project(xn, self.projector, lang)


def restore_vision_(weights):
    """Reconstruct the previous CANN weights for paired benchmarking."""
    from .fast import make_vision_attn_nz_weights, make_vision_mlp_nz_weights

    tower = weights.pop("vision.native", None)
    if tower is None:
        return

    def put(name, pair):
        weights[name + ".weight"], weights[name + ".bias"] = pair

    put(_layer(0) + ".layer_norm1", tower.initial)
    for i, (qkv, out, ln2, fc1, fc2, next_norm) in enumerate(tower.layers):
        p = _layer(i)
        w, b = unpack(qkv)
        for q, a, c in zip("qkv", w.chunk(3), b.chunk(3)):
            put(f"{p}.self_attn.{q}_proj", (a, c))
        put(p + ".self_attn.out_proj", unpack(out))
        put(p + ".layer_norm2", ln2)
        w, b = unpack(fc1)
        put(p + ".mlp.fc1", (w[:VIS_H], b[:VIS_H]))
        w, b = unpack(fc2)
        put(p + ".mlp.fc2", (w[:, :VIS_H], b))
        put(_norm_after(i), next_norm)
    put(_MP, unpack(tower.projector))
    weights.update(make_vision_attn_nz_weights(make_vision_mlp_nz_weights(weights)))
