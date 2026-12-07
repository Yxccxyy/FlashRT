"""Replay each action FA bucket with new device lengths and poisoned padding."""
import argparse
import random

import torch
import torch_npu  # noqa: F401

from flash_rt.npu.core.native_kernels import ActionFA950
from flash_rt.npu.models.pi05.attention import fused_infer_attention


@torch.inference_mode()
def main():
    torch.manual_seed(19)
    torch.set_num_threads(4)
    rng = random.Random(19)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", "--chunk", type=int, choices=(10, 50), default=10)
    chunk = parser.parse_args().horizon
    op = ActionFA950(chunk)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        low = 513
        for capacity in (656, 672, 688, 704):
            valid = torch.full((), capacity, dtype=torch.int32, device="npu")
            q = torch.randn(chunk, 2048).bfloat16().npu()
            cache = torch.zeros(2, 768, 256, dtype=torch.bfloat16, device="npu")
            bound = op.bind_padded(chunk, capacity + chunk, valid=valid)
            assert bound is not None, "rebuild the 950 library with fixed bucket support"
            bound(q, *cache.unbind())
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                actual = bound(q, *cache.unbind())

            lengths = list(range(low, capacity + 1))
            rng.shuffle(lengths)
            for length in lengths:
                exact = torch.randn(2, length + chunk, 256).bfloat16()
                padded = torch.full((2, 768, 256), float("nan"), dtype=torch.bfloat16)
                padded[:, :length] = exact[:, :length]
                padded[:, capacity:capacity + chunk] = exact[:, length:]
                cache.copy_(padded)
                valid.fill_(length)
                graph.replay()

                k, v = exact.npu().unbind()
                expected = fused_infer_attention(q, k, v, 8, 1)
                got, ref = actual.cpu(), expected.cpu()
                assert torch.isfinite(got).all(), (capacity, length)
                assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), (
                    capacity, length, (got != ref).sum().item(), (got - ref).abs().max().item())
            print(f"One graph, prefix {low}..{capacity}, bitwise match with exact attention")
            low = capacity + 1


if __name__ == "__main__":
    main()
