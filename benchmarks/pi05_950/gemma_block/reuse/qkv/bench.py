import torch
import torch_npu
from flash_rt.npu.core.native_kernels import EncoderCV950

torch.set_num_threads(4)
torch.manual_seed(17)
x = torch.randn(666, 2048).bfloat16().npu()
w = torch.randn(10, 128, 256, 16).bfloat16().npu()
cos, sin = torch.randn(2, 666, 256).npu().unbind()
k, v = torch.empty(2, 716, 256, dtype=torch.bfloat16).npu().unbind()
op = EncoderCV950()
for _ in range(8):
    op(x, w, cos, sin, k, v)
torch.npu.synchronize()
