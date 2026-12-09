"""Run explicit request groups on one fused 950DT Pi0.5 frontend."""
from collections.abc import Mapping
from dataclasses import dataclass
from statistics import median
from time import perf_counter

import numpy as np
import torch

from flash_rt.npu.core.acl_runtime import NativeReplay
from flash_rt.npu.core.npu_graph import NpuGraph
from .grouped import make_group_weights, run_group


@dataclass(eq=False)
class Pi05Request:
    prompt: str
    state: np.ndarray
    obs: dict
    noise: np.ndarray | None = None
    deadline_ms: float | None = None


def _capture(slots, weights):
    # All sizes borrow the same prefix of slots. Only one graph runs at a time.
    first = slots[0]
    stream = first.stream

    def forward():
        if len(slots) == 1:
            first._run()
        else:
            run_group(slots, weights)

    forward()
    torch.npu.synchronize()
    graph = NpuGraph(stream=stream)
    with graph:
        forward()
        handle = first.runtime.capture_handle(stream.npu_stream)
    torch.npu.synchronize()
    inputs = [(host, device.data_ptr()) for r in slots for host, device in
              ((r.host_images, r.raw_images), (r.host_noise, r.noise))]
    outputs = [(device.data_ptr(), host) for r in slots for device, host in
               ((r.out, r.host_raw), (r.robot, r.host_robot))]
    return NativeReplay(first.runtime, handle, stream.npu_stream,
                        owner=(graph, slots, weights), inputs=inputs, outputs=outputs)


class _InvalidRequest(ValueError):
    """A request failed input preparation before the graph was launched."""


class Pi05Scheduler:
    """Dispatch ready state-conditioned requests on one dedicated frontend.

    capacity is a common text bucket. Use 192 for the full fixed-prompt range,
    or a smaller bucket when the workload permits it. Capture happens once at
    construction. The scheduler and its frontend must have one dispatch owner.
    """

    def __init__(self, pipe, *, capacity=192, sizes=(2, 3, 4, 5), host_margin_ms=0.4):
        sizes = sorted(set(sizes))
        if not sizes or any(n not in (2, 3, 4, 5) for n in sizes):
            raise ValueError("select graph sizes from 2..5")
        if host_margin_ms < 0:
            raise ValueError("host_margin_ms must be nonnegative")
        if not (pipe._is_950dt and pipe._fused_ops and pipe._native_io
                and pipe.chunk_size == 10 and pipe.num_views == 2
                and pipe._state_prompt_mode == "fixed" and not pipe.use_int8
                and capacity in pipe._fixed_runners):
            raise ValueError("requires fixed-bucket fused 950DT BF16, two views, M=10")
        self.pipe = pipe
        self.capacity = capacity
        weights = make_group_weights(pipe.wfast)
        self.slots = [pipe._make_runner(capacity, fixed=True) for _ in range(max(sizes))]
        for slot in self.slots:
            slot.host_images.array.fill(0)
            slot.host_noise.array.fill(0)
        self.graphs = {}
        self.costs_ms = {}
        for size in [1, *sizes]:
            replay = _capture(self.slots[:size], weights)
            self.graphs[size] = replay
            replay.execute()
            samples = []
            for _ in range(3):
                start = perf_counter()
                replay.execute()
                samples.append((perf_counter() - start) * 1000)
            self.costs_ms[size] = median(samples) + host_margin_ms * size

    def run(self, batch):
        """Return independent raw_actions and actions arrays for every request."""
        if not batch:
            return []
        if len(batch) not in self.graphs:
            raise ValueError("batch size was not captured")
        slots = self.slots[:len(batch)]
        ids, lengths = [], []
        try:
            for slot, req in zip(slots, batch):
                if req.state is None:
                    raise ValueError("each request needs its own state")
                if not isinstance(req.obs, Mapping):
                    raise ValueError("observation must be a mapping of camera inputs")
                tokens = self.pipe._tokenize(req.prompt, req.state)
                if not 0 < len(tokens) <= self.capacity:
                    raise ValueError(f"prompt length {len(tokens)} outside group capacity {self.capacity}")
                ids.extend(tokens)
                lengths.append(len(tokens))
                self.pipe._stage_native(slot, req.obs, req.noise)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            raise _InvalidRequest(str(exc)) from exc
        # Upload token IDs and look up embeddings once for the entire group.
        embeddings = self.pipe._language_embeddings(ids)
        for slot, rows in zip(slots, embeddings.split(lengths)):
            slot.set_language_embeddings(rows)
        # Finish all prompt uploads before replay on the capture stream.
        torch.npu.current_stream().synchronize()
        self.graphs[len(batch)].execute()
        return [self.pipe._native_result(slot) for slot in slots]
