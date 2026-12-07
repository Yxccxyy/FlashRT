"""Check the production GateUp against independent BF16 projections and GeGLU."""
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from flash_rt.npu.core.native_kernels import EncoderGU950
from flash_rt.npu.models.pi05.fast import encoder_gu_weight


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(37)
    gate, up = (torch.randn(16384, 2048).mul_(2048 ** -0.5).bfloat16() for _ in range(2))
    packed = encoder_gu_weight(gate, up).npu()
    gate, up = gate.npu(), up.npu()
    kernel = EncoderGU950()
    lengths = (1, 55, 56, 57, 111, 112, 113, 512, 513, 576, 577, 640, 641,
               664, 665, 666, 667, 668, 671, 672, 673, 704, 705, 768, 769, 899, 1024)
    for rows in lengths:
        x = torch.randn(rows, 2048).bfloat16().npu()
        ref = F.gelu(F.linear(x, gate), approximate="tanh") * F.linear(x, up)
        actual = kernel(x, packed)
        if not torch.equal(ref.cpu().view(torch.int16), actual.cpu().view(torch.int16)):
            raise AssertionError(f"BF16 mismatch at {rows} rows")
    print(f"Bitwise match for {len(lengths)} lengths")


if __name__ == "__main__":
    main()
