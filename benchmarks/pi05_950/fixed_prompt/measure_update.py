"""Time synchronized fixed-bucket input updates without a checkpoint."""
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch_npu  # noqa: F401

from flash_rt.npu.models.pi05.captured import _CapturedRunner
from flash_rt.npu.models.pi05.fast import make_rope_tables


def bucket(dense):
    r = _CapturedRunner.__new__(_CapturedRunner)
    r.num_views, r.lang_len, r.chunk = 2, 160, 10
    r._active_lang_len = r.lang_len
    p = r.prefix_len
    r.lang = torch.zeros(r.lang_len, 2048, dtype=torch.bfloat16, device="npu")
    r.valid_prefix = torch.full((), p, dtype=torch.int32, device="npu")
    r.cos_t, r.sin_t = make_rope_tables(p + r.chunk, 256, "npu")
    r.prompt_rope = tuple(t[p - r.lang_len:].clone() for t in (r.cos_t, r.sin_t))
    r.encoder_mask = r.decoder_mask = None
    if dense:
        r.encoder_mask = torch.zeros(1, 1, p, p, dtype=torch.bool, device="npu")
        r.decoder_mask = torch.zeros(1, 1, r.chunk, p + r.chunk, dtype=torch.bool, device="npu")
    return r


def original(r, embeds):
    # eddbdc5d refreshed every length-dependent input on every frame.
    n = len(embeds)
    r.lang[:n].copy_(embeds)
    r.lang[n:].zero_()
    p = r.prefix_len
    start = p - r.lang_len
    r.valid_prefix.fill_(start + n)
    for mask in (r.encoder_mask, r.decoder_mask):
        if mask is not None:
            mask[..., start:start + n].fill_(False)
            mask[..., start + n:p].fill_(True)
    for table, source in zip((r.cos_t, r.sin_t), r.prompt_rope):
        table[p:].copy_(source[n:n + r.chunk])


def compare(inputs, dense):
    old, new = bucket(dense), bucket(dense)
    for x in inputs:
        original(old, x)
        new.set_language_embeddings(x)
        for key in ("lang", "valid_prefix", "cos_t", "sin_t", "encoder_mask", "decoder_mask"):
            ref = getattr(old, key)
            if ref is not None and not torch.equal(ref.cpu(), getattr(new, key).cpu()):
                raise AssertionError(key)

    stream = torch.npu.current_stream()
    stream.synchronize()
    updates = [lambda x: original(old, x), new.set_language_embeddings]
    samples = [[], []]
    for turn in range(10):
        for i, x in enumerate(inputs):
            for j in ((0, 1) if (turn + i) % 2 == 0 else (1, 0)):
                start = perf_counter_ns()
                updates[j](x)
                stream.synchronize()
                samples[j].append((perf_counter_ns() - start) / 1000)
    return {name: dict(median_us=median(times), mean_us=sum(times) / len(times))
            for name, times in zip(("original", "updated"), samples)}


@torch.inference_mode()
def main():
    path = Path(__file__).resolve().parents[1] / "baseline" / "tokens.json"
    lengths = list(map(len, json.loads(path.read_text())))
    torch.manual_seed(19)
    inputs = [torch.randn(n, 2048).bfloat16().npu() for n in lengths]
    report = dict(device=torch.npu.get_device_name(0), torch=torch.__version__,
                  torch_npu=torch_npu.__version__, frames=len(inputs), passes=10,
                  same_length=sum(a == b for a, b in zip(lengths, lengths[1:])),
                  native=compare(inputs, False), dense=compare(inputs, True))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
