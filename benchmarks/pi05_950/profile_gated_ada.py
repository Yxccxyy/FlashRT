"""Typical Pi0.5 gated calls for msprof op. Prepare all inputs on CPU."""
import argparse

import torch
import torch_npu  # noqa: F401

from flash_rt.npu.core.native_kernels import GatedAdaRms950


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=1)
    options = parser.parse_args()
    if options.calls < 1:
        parser.error("--calls must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(125)

    def rand(shape, dtype=torch.bfloat16):
        return torch.randn(shape).to(dtype).npu()

    kernel = GatedAdaRms950()
    args = (rand((50, 1024), torch.float32), rand((50, 1024)), rand(1024),
            rand(1024), rand(1024, torch.float32))
    torch.npu.synchronize()
    for _ in range(options.calls):
        result = kernel(*args)
    torch.npu.synchronize()
    print(kernel.library._name, [tuple(t.shape) for t in result])


if __name__ == "__main__":
    main()
