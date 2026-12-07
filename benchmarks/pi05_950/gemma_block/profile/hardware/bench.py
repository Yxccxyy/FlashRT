"""Launch only the production Gemma block with a fixed, synthetic prefix."""
import torch
import torch_npu  # noqa: F401

from flash_rt.npu.core.native_kernels import EncoderCV950


def rand(*shape, scale=1.0):
    return torch.randn(*shape).mul_(scale).bfloat16().npu()


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(19)
    mega = EncoderCV950().gemma_block
    if mega is None:
        raise RuntimeError("Build the library with FLASHRT_NPU_GEMMA_MEGA=1")
    n = 666
    angles = torch.randn(n, 128).repeat(1, 2)
    args = (
        rand(n, 2048), rand(2048), rand(10, 128, 256, 16, scale=2048**-0.5),
        angles.cos().npu(), angles.sin().npu(), rand(n + 50, 256), rand(n + 50, 256),
        rand(8, 128, 256, 16, scale=2048**-0.5), rand(2048),
        rand(64, 2, 128, 256, 16, scale=2048**-0.5),
        rand(8, 1024, 256, 16, scale=16384**-0.5),
    )
    for _ in range(8):
        mega(*args)
    torch.npu.synchronize()


if __name__ == "__main__":
    main()
