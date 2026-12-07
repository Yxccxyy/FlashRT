"""Check every serving length, including BF16 ties and unused cache rows."""
import torch
import torch_npu  # noqa: F401

from flash_rt.npu.core.native_kernels import ActionFA950
from flash_rt.npu.models.pi05.attention import fused_infer_attention


def main():
    torch.manual_seed(19)
    torch.set_num_threads(4)
    op = ActionFA950()
    for length in range(641, 769):
        q = torch.randn(50, 2048).bfloat16().npu()
        # Poison spare capacity to catch accidental reads past the live cache.
        kv = torch.full((2, 800, 256), float("nan"), dtype=torch.bfloat16)
        kv[:, :length] = torch.randn(2, length, 256)
        k, v = kv.npu()[:, :length].unbind()
        for scale in (1, 8):
            x = q * scale
            expected = fused_infer_attention(x, k, v, 8, 1)
            actual = op(x, k, v)
            assert torch.isfinite(actual).all(), length
            assert torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16)), (length, scale)

    # With uniform attention, these two columns average to exact BF16
    # midpoints. CANN rounds both signs away from zero.
    q.zero_()
    v.fill_(1)
    v[:384] += 1 / 128
    v[:, 1].neg_()
    actual = op(q, k, v).cpu()
    expected = fused_infer_attention(q, k, v, 8, 1).cpu()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert actual[0, :2].tolist() == [1 + 1 / 128, -1 - 1 / 128]
    print("128 lengths x 2 scales and signed BF16 midpoint case passed")


if __name__ == "__main__":
    main()
