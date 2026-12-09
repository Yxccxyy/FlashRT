"""Single-owner scheduling for the fused 950DT Pi0.5 frontend.

The caller owns the arrival queue. Pass a snapshot of ready requests to
select(), run the returned batch, then deliver its results in the same order.
Deadlines and now_ms use the same clock. The optional queue can briefly group
near-simultaneous arrivals without deadlines.
"""
from collections.abc import Mapping
from concurrent.futures import Future
from dataclasses import dataclass
from math import inf, isfinite
from numbers import Real
from queue import Full
from statistics import median
from threading import Condition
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


def _deadline(request):
    return inf if request.deadline_ms is None else request.deadline_ms


def choose_batch(ready, now_ms, costs_ms):
    """Plan a bounded EDF prefix, minimizing misses then completion time.

    Only dispatch the first group. Replan at each completion so new arrivals
    can change the next group. Ties prefer a larger first dispatch.
    """
    if not ready:
        return []
    ordered = sorted(ready, key=_deadline)[:2 * max(costs_ms)]
    # For a fixed prefix and miss count, an earlier finish dominates every
    # later one: the remaining requests and their deadlines are identical.
    plans = [{} for _ in range(len(ordered) + 1)]
    plans[0][0] = (now_ms, 0)
    for i, choices in enumerate(plans[:-1]):
        for size, cost in costs_ms.items():
            end = i + size
            if end > len(ordered):
                continue
            for misses, (start, first) in choices.items():
                finish = start + cost
                late = misses + sum(finish > _deadline(r) for r in ordered[i:end])
                candidate = (finish, first or -size)
                if late not in plans[end] or candidate < plans[end][late]:
                    plans[end][late] = candidate
    _, negative_size = plans[-1][min(plans[-1])]
    size = -negative_size
    return ordered[:size]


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

    def select(self, ready, now_ms):
        return choose_batch(ready, now_ms, self.costs_ms)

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


@dataclass(eq=False)
class _Pending:
    request: Pi05Request
    future: Future
    submitted: float
    deadline_ms: float | None


class Pi05Queue:
    """Concurrent producers, one NPU owner calling dispatch_once().

    Deadlines are absolute perf_counter() milliseconds. Keep request buffers
    unchanged until the future completes. By default dispatch never waits to
    fill a batch. A positive coalesce_ms bounds the optional wait from the
    first submission. Any request with a deadline ends this wait.
    """

    def __init__(self, scheduler, *, max_pending=128, coalesce_ms=0.0):
        if max_pending < 1:
            raise ValueError("max_pending must be positive")
        if not 0 <= coalesce_ms < inf:
            raise ValueError("coalesce_ms must be finite and nonnegative")
        self._window = coalesce_ms / 1000
        self.scheduler = scheduler
        self.max_pending = max_pending
        self._ready = []
        self._changed = Condition()

    def _discard_cancelled(self):
        # Acknowledge cancellation to concurrent.futures.wait/as_completed.
        for p in self._ready.copy():
            if p.future.cancelled():
                p.future.set_running_or_notify_cancel()
                self._ready.remove(p)

    def submit(self, request):
        # Snapshot scheduling metadata before admission. A malformed deadline
        # must never prevent other producers' requests from being selected.
        deadline = request.deadline_ms
        if deadline is not None:
            if not isinstance(deadline, Real) or not isfinite(deadline):
                raise ValueError("deadline_ms must be a finite timestamp or None")
            deadline = float(deadline)
        with self._changed:
            self._discard_cancelled()
            if len(self._ready) >= self.max_pending:
                raise Full("Pi0.5 request queue is full")
            pending = _Pending(request, Future(), perf_counter(), deadline)
            self._ready.append(pending)
            self._changed.notify()
            return pending.future

    def dispatch_once(self, timeout=None):
        """Run at most one batch. Return the number served, or zero on idle."""
        with self._changed:
            if not self._changed.wait_for(lambda: self._ready, timeout):
                return 0
            self._discard_cancelled()
            if self._window and self._ready:
                limit = min(self.max_pending, max(self.scheduler.costs_ms))
                remaining = self._ready[0].submitted + self._window - perf_counter()
                if remaining > 0:
                    self._changed.wait_for(
                        lambda: len(self._ready) >= limit or any(
                            p.deadline_ms is not None for p in self._ready),
                        timeout=remaining)
                    self._discard_cancelled()
            selected = self.scheduler.select(self._ready, perf_counter() * 1000)
            for p in selected:
                self._ready.remove(p)
            active = [p for p in selected if p.future.set_running_or_notify_cancel()]
        if not active:
            return 0
        if len(active) != len(selected):
            # A cancellation race can leave an uncaptured group size.
            for p in active:
                self._deliver([p])
        else:
            self._deliver(active)
        return len(active)

    def _deliver(self, active):
        try:
            outputs = self.scheduler.run([p.request for p in active])
            if len(outputs) != len(active):
                raise RuntimeError("scheduler returned the wrong number of outputs")
        except Exception as exc:
            if isinstance(exc, _InvalidRequest) and len(active) > 1:
                # Isolate bad inputs. Never retry a failed device execution.
                for p in active:
                    self._deliver([p])
                return
            for p in active:
                p.future.set_exception(exc)
        else:
            for p, output in zip(active, outputs):
                p.future.set_result(output)
