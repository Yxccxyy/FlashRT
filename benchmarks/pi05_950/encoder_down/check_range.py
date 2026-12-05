"""Compare every supported observation length against CANN with a fixed random sample."""
import csv
import sys

import torch
import torch_npu  # noqa: F401
from flash_rt.npu.core.native_kernels import EncoderDown950
from flash_rt.npu.models.pi05.fast import encoder_down_weight


def main():
    torch.set_num_threads(4)
    torch.manual_seed(934)
    op = EncoderDown950()
    weight = (torch.randn(2048, 16384) / 128).bfloat16().npu()
    packed = encoder_down_weight(weight, op.N)
    x = torch.randn(1024, 16384).bfloat16().npu()
    residual = torch.randn(1024, 2048).bfloat16().npu()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("rows", "different_elements"))
    failed = False
    for n in range(513, 1025):
        expected = residual[:n] + torch.nn.functional.linear(x[:n], weight)
        actual = op(x[:n], packed, residual[:n])
        diff = int((actual.cpu().view(torch.int16) != expected.cpu().view(torch.int16)).sum())
        writer.writerow((n, diff))
        failed |= diff != 0
    if failed:
        raise SystemExit("Projection differs from CANN")


if __name__ == "__main__":
    main()
