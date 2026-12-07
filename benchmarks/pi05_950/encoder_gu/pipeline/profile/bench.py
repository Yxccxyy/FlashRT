"""One fixed BF16 input and packed weight for msprof kernel replay."""
import torch
import torch_npu  # noqa: F401

from flash_rt.npu.core.native_kernels import EncoderGU950


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(19)
    x = torch.randn(666, 2048).bfloat16().npu()
    w = torch.randn(64, 2, 128, 256, 16).bfloat16().npu()
    kernel = EncoderGU950()
    for _ in range(8):
        out = kernel(x, w)
    torch.npu.synchronize()
