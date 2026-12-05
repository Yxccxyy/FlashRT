"""950DT Pi0.5 RGB input through patch projection and positional embedding."""
import ctypes as C
from dataclasses import dataclass

from .native_kernels import _Dispatch950, _NativeLibrary


def _indices():
    # An AIV loads eight adjacent 14x14 RGB patches, padding each row
    # from 336 to 352 bytes. Gather offsets address converted FP32 words.
    indices = []
    for patch in range(8):
        offsets = [4 * (row * 352 + patch * 42 + col * 3 + channel)
                   for channel in range(3) for row in range(14) for col in range(14)]
        indices.extend(offsets + [0] * 52)
    return indices


def _pack(weight, bias):
    import torch.nn.functional as F

    # Pad K from 588 to 640. Zero weights discard the duplicated pixels.
    padded = F.pad(weight.reshape(1152, 588), (0, 52))
    packed = padded.reshape(8, 144, 80, 8).transpose(1, 2).contiguous()
    return packed, bias.reshape(8, 144).repeat(1, 4)


@dataclass(init=False)
class Image950(_Dispatch950, _NativeLibrary):
    """Keep lookup tables and packed weights alive through graph replay."""
    indices: object
    lut: object
    packed: object
    bias: object
    position: object

    def __init__(self, weights, prefix):
        import torch

        super().__init__()
        self.launch = self.library.flashrt_npu_image_950
        self.launch.argtypes = [C.c_void_p] * 9 + [C.c_int]
        self.launch.restype = C.c_int
        key = prefix + ".embeddings."
        weight = weights[key + "patch_embedding.weight"]
        bias = weights[key + "patch_embedding.bias"]
        self.position = weights[key + "position_embedding.weight"].contiguous()
        device = weight.device
        for value, dtype, shape in (
            (weight, torch.float32, (1152, 3, 14, 14)),
            (bias, torch.float32, (1152,)),
            (self.position, torch.bfloat16, (256, 1152)),
        ):
            if value.device != device or device.type != "npu" or value.dtype != dtype or value.shape != shape:
                raise ValueError("invalid Pi0.5 image embedding weights")
        self.packed, self.bias = _pack(weight, bias)
        self.indices = torch.tensor(_indices(), device=device, dtype=torch.int32)
        # A 256-element ramp alone rounds differently on the 950DT.
        # Replay the image-shaped expression once to preserve its BF16 rounding.
        ramp = torch.arange(256, dtype=torch.uint8).repeat(2 * 224 * 224 * 3 // 256)
        ramp = ramp.reshape(2, 224, 224, 3).to(device)
        normalized = (ramp.permute(0, 3, 1, 2).float() / 127.5 - 1.0).bfloat16()
        self.lut = normalized.permute(0, 2, 3, 1).reshape(-1)[:256].float()

    def __call__(self, raw):
        import torch

        if (raw.dtype != torch.uint8 or raw.ndim != 4 or raw.shape[1:] != (224, 224, 3)
                or not 1 <= raw.shape[0] <= 3 or not raw.is_contiguous() or raw.device != self.lut.device):
            raise ValueError("expected contiguous NPU uint8 (views,224,224,3) input")
        views = raw.shape[0]
        tokens = torch.empty((views, 256, 640), device=raw.device, dtype=torch.float32)
        result = torch.empty((views, 256, 1152), device=raw.device, dtype=torch.bfloat16)
        args = raw, self.indices, self.lut, tokens, self.packed, self.bias, self.position, result
        code = self.launch(torch.npu.current_stream(raw.device).npu_stream,
                           *(t.data_ptr() for t in args), views)
        if code:
            raise RuntimeError(f"native image projection rejected arguments: {code}")
        return result
