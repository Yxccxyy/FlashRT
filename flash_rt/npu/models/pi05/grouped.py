"""Share row-wise 950DT action projections across independent M=10 graphs."""

import torch

from flash_rt.npu.core.native_kernels import ActionAdaGU950, ActionDown950, ActionOut950, ActionQKV950
from . import fast

_CHUNK = 10
_ROWS = 50


def make_group_weights(wfast):
    """Reuse packed BF16 panels. Only the row-count-specific launchers change."""
    if getattr(wfast.get("action_qkv_kernel"), "chunk", None) != _CHUNK:
        raise ValueError("grouped inference requires fused 950DT M=10 weights")
    return dict(wfast, grouped_qkv=ActionQKV950(chunk=_ROWS),
                action_out_kernel=ActionOut950(chunk=_ROWS),
                action_ada_gu_kernel=ActionAdaGU950(chunk=_ROWS),
                action_down_kernel=ActionDown950(chunk=_ROWS))


def run_group(runners, weights):
    """Capture one joint denoising loop, keeping each request's KV and RoPE private."""
    if not 2 <= len(runners) <= _ROWS // _CHUNK or len(set(map(id, runners))) != len(runners):
        raise ValueError("expected 2 to 5 distinct runners")
    first = runners[0]
    for r in runners:
        if (r.chunk != _CHUNK or r.decoder_int8 is not None or r.valid_prefix is None
                or r.encoder_mask is not None or r.decoder_mask is not None
                or getattr(r.attention_kernel, "valid", None) is not r.valid_prefix
                or r.action_tail is None or r.robot_params is None or r.ada_kernel is None):
            raise ValueError("grouped inference requires fused 950DT BF16 M=10 fixed buckets "
                             "with native attention and action output")
        if (r.wfast is not first.wfast
                or r.wfast.get("action_qkv_kernel") is not weights["action_qkv_kernel"]
                or r.styles is not first.styles or r.num_steps != first.num_steps):
            raise ValueError("grouped runners must share weights, styles and denoising steps")

    for r in runners:
        r._encode()

    # Only row-wise operators see padding. Reuse zero rows throughout capture.
    pad = _ROWS - _CHUNK * len(runners)
    act_pad = [first.noise.new_zeros((pad, fast.DEC_D))] if pad else []
    # FA and O run on one capture stream. O consumes every slice before the
    # next layer overwrites it, so the entire loop needs just one buffer.
    attention = first.lang.new_empty((_ROWS, fast.DEC_NH * fast.DEC_HD))
    if pad:
        attention[-pad:].zero_()
    # Each request's final ten rotary rows already start at its live prefix.
    # Gather them once per replay, then use prefix=0 in compact QKV storage.
    rope_pad = [first.cos_t.new_zeros((pad, fast.DEC_HD))] if pad else []
    cos = torch.cat([r.cos_t[-_CHUNK:] for r in runners] + rope_pad)
    sin = torch.cat([r.sin_t[-_CHUNK:] for r in runners] + rope_pad)
    keys = first.lang.new_empty((_ROWS, fast.DEC_HD))
    values = torch.empty_like(keys)
    slots = list(zip(runners, keys.split(_CHUNK), values.split(_CHUNK), attention.split(_CHUNK)))
    states = [r.noise for r in runners]
    attn, mlp, top = first.styles
    for s in range(first.num_steps):
        x = torch.cat([r.action_tail.input(t) for r, t in zip(runners, states)] + act_pad)
        pending = pending_gate = None
        for i in range(fast.DEC_L):
            p = f"{fast._DP}.{i}"
            gamma, shift, gate = attn[s][i]
            norm, x = first.ada_kernel(x, pending, pending_gate, gamma, shift)
            query = weights["grouped_qkv"](
                norm, weights[p + ".qkv.packed"], cos, sin, keys, values, 0)
            # Attention still sees only this request's prefix and ten actions.
            for q, (r, kr, vr, dst) in zip(query.split(_CHUNK), slots):
                k, v = r.kbufs[i], r.vbufs[i]
                suffix = slice(r.prefix_len, r.prefix_len + _CHUNK)
                k[suffix].copy_(kr)
                v[suffix].copy_(vr)
                r.attention_kernel(q, k, v, out=dst)
            branch = fast.action_out(attention, weights, p)
            gamma, shift, pending_gate = mlp[s][i]
            hidden, x = weights["action_ada_gu_kernel"](
                x, branch, gate, gamma, shift, weights[p + ".gu.packed"])
            pending = fast.action_down(hidden, weights, p)
        out, _ = first.ada_kernel(x, pending, pending_gate, *top[s][:2])
        final = s == first.num_steps - 1
        states = [r.action_tail.update(rows, t, 1.0 / first.num_steps,
                                       r.out if final else None, r.robot_params if final else None)
                  for r, t, rows in zip(runners, states, out.split(_CHUNK))]
