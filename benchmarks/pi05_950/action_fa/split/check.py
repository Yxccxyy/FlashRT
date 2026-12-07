"""Exercise every tail, both signs of Q, cross-split weights and spare KV capacity."""
import torch
import torch_npu  # noqa: F401

from flash_rt.npu.core.native_kernels import ActionFA950
from micro import SPLITS, Split


def main():
    torch.manual_seed(91)
    torch.set_num_threads(4)
    ops = {i: Split(i) for i in SPLITS}
    baseline = ActionFA950()
    q = torch.zeros(400, 256, dtype=torch.bfloat16)
    q[::2, 0], q[1::2, 0] = 16, -16
    query = q.reshape(50, 2048).npu()
    for n in range(641, 769):
        # The first and last KV rows are in distinct partitions. All interior
        # values are zero. Both signs give the same denominator. Tail NaNs
        # must never enter either the local or global reduction.
        k, v = torch.full((2, 800, 256), float("nan"), dtype=torch.bfloat16)
        k[:n].zero_()
        v[:n].zero_()
        k[0, 0], k[n - 1, 0] = 9, -8
        v[0].fill_(1)
        v[n - 1].fill_(-1)
        expected = ((q.float() @ k[:n].float().T / 16).softmax(-1) @ v[:n].float())
        keys, values = k.npu()[:n], v.npu()[:n]
        for i, op in ops.items():
            y = op(query, keys, values).cpu().reshape(400, 256)
            torch.testing.assert_close(y.float(), expected, rtol=0.005, atol=0.002,
                                       msg=lambda msg: f"length {n} variant {i}: {msg}")
        x, keys, values = [torch.randn(*shape).bfloat16().npu()
                           for shape in ((50, 2048), (n, 256), (n, 256))]
        target = baseline(x, keys, values).cpu()
        got = ops[-2](x, keys, values).cpu()
        assert torch.equal(target.view(torch.int16), got.view(torch.int16)), n
    print("128 lengths passed, including ordered bitwise comparison")


if __name__ == "__main__":
    main()
