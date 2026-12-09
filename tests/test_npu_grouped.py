"""Check grouped graph wiring against the single-request loop using CPU stand-ins."""
from types import SimpleNamespace

import pytest
import torch

from flash_rt.npu.models.pi05 import fast, grouped


def ada(x, branch, gate, gamma, shift):
    if branch is not None:
        x = x + branch * gate
    return x * gamma + shift, x


def qkv(x, weight, cos, sin, k, v, prefix):
    assert (len(x) == 50 and prefix == 0) or (len(x) == 10 and prefix > 0)
    suffix = slice(prefix, prefix + len(x))
    k[suffix].copy_(x * weight + cos[suffix])
    v[suffix].copy_(x + sin[suffix])
    return x + cos[suffix] - sin[suffix]


qkv.chunk = 10


class Attention:
    def __init__(self, valid, prefix):
        self.valid = valid
        self.prefix = prefix

    def __call__(self, q, k, v, *, out=None):
        suffix = slice(self.prefix, self.prefix + 10)
        result = q + k[0] + k[suffix] + v[0] + v[suffix] + self.valid
        if out is None:
            return result
        self.destination = out
        return out.copy_(result)


def update(hidden, state, dt, output=None, robot=None):
    assert hidden.shape == state.shape
    result = state - dt * hidden
    if output is not None:
        output.copy_(result)
        robot.copy_(result + 3)
    else:
        assert robot is None
    return result


def runner(index, weights, styles):
    valid = torch.tensor(index + 1)
    prefix = 16 + index
    # Keep sentinel rows past the action suffix, as in the padded native cache.
    k, v = [[torch.zeros(prefix + 10 + 7, 1) for _ in range(fast.DEC_L)] for _ in range(2)]
    positions = torch.arange(prefix + 10).view(-1, 1).float()
    positions[prefix:] = torch.arange(10).view(-1, 1) + valid

    def encode():
        for i in range(fast.DEC_L):
            k[i][:prefix].fill_(index + i)
            v[i][:prefix].fill_(index - i)
            k[i][prefix + 10:].fill_(777)
            v[i][prefix + 10:].fill_(-777)

    noise = torch.arange(10.).view(-1, 1) + index
    return SimpleNamespace(
        chunk=10, decoder_int8=None, valid_prefix=valid, encoder_mask=None, decoder_mask=None,
        attention_kernel=Attention(valid, prefix), action_tail=SimpleNamespace(input=torch.neg, update=update),
        robot_params=torch.empty_like(noise), ada_kernel=ada, wfast=weights, styles=styles,
        num_steps=2, _encode=encode, noise=noise, lang=noise, kbufs=k, vbufs=v,
        cos_t=positions, sin_t=-positions * 2, prefix_len=prefix, out=torch.empty_like(noise))


@pytest.mark.parametrize("count", [2, 3, 4, 5])
def test_group_matches_independent_denoising(monkeypatch, count):
    for name, value in dict(DEC_L=2, DEC_D=1, DEC_HD=1, DEC_NH=1).items():
        monkeypatch.setattr(fast, name, value)

    def project(x, weight):
        return x * weight

    def joint(x, branch, gate, gamma, shift, weight):
        norm, residual = ada(x, branch, gate, gamma, shift)
        return norm * weight, residual

    def adapter(fn):
        def build(chunk):
            assert chunk == 50

            def launch(x, *args):
                assert x.shape == (50, 1)
                return fn(x, *args)
            return launch
        return build

    addresses = []

    def project_attention(x, weight):
        addresses.append(x.data_ptr())
        assert not x[count * 10:].any()
        return project(x, weight)

    monkeypatch.setattr(grouped, "ActionQKV950", adapter(qkv))
    monkeypatch.setattr(grouped, "ActionOut950", adapter(project_attention))
    monkeypatch.setattr(grouped, "ActionDown950", adapter(project))
    monkeypatch.setattr(grouped, "ActionAdaGU950", adapter(joint))
    wf = dict(action_qkv_kernel=qkv, action_out_kernel=project,
              action_down_kernel=project, action_ada_gu_kernel=joint)
    for i in range(fast.DEC_L):
        for name in ("qkv", "out", "gu", "mlp.down_proj"):
            wf[f"{fast._DP}.{i}.{name}.packed"] = 0.25 * (i + 1)
    styles = ([[(1, s, 0.5), (2, 1, 0.25)] for s in range(2)],
              [[(2, 0, 0.25), (1, s, 0.5)] for s in range(2)],
              [(1, 1, None), (2, 0, None)])
    runners = [runner(i, wf, styles) for i in range(count)]
    weights = grouped.make_group_weights(wf)
    assert wf["action_qkv_kernel"] is qkv
    assert wf["action_out_kernel"] is project
    grouped.run_group(runners, weights)

    assert len(addresses) == 4 and len(set(addresses)) == 1
    for i, actual in enumerate(runners):
        dst = actual.attention_kernel.destination
        assert dst.data_ptr() == addresses[0] + i * dst.nbytes
        ref = runner(i, wf, styles)
        ref._encode()
        state = ref.noise
        for s in range(ref.num_steps):
            hidden = fast.decoder_step_fast_nocat(
                ref.action_tail.input(state), ref.kbufs, ref.vbufs, wf,
                *(style[s] for style in styles), ref.prefix_len, ref.chunk,
                ref.cos_t, ref.sin_t, ada_kernel=ada, attention_kernel=ref.attention_kernel)
            state = update(hidden, state, 1 / ref.num_steps)
        assert torch.equal(actual.out, state)
        assert torch.equal(actual.robot_params, state + 3)
        for a, b in zip(actual.kbufs + actual.vbufs, ref.kbufs + ref.vbufs):
            assert torch.equal(a, b)


def test_reject_invalid_group_before_encoding():
    wf = dict(action_qkv_kernel=qkv)
    a, b = (runner(i, wf, None) for i in range(2))
    for group in ([], [a], [a, a], [a, b] * 3):
        with pytest.raises(ValueError, match="distinct"):
            grouped.run_group(group, wf)
    b.decoder_mask = object()
    with pytest.raises(ValueError, match="native attention"):
        grouped.run_group([a, b], wf)
    assert not a.kbufs[1].any()
