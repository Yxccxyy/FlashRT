from concurrent.futures import ThreadPoolExecutor
from queue import Full
from types import SimpleNamespace

import pytest

from flash_rt.npu.models.pi05.scheduler import Pi05Queue, Pi05Request, choose_batch


def request(name, deadline=None):
    return Pi05Request(name, [], {}, deadline_ms=deadline)


def test_edf_stable_and_no_wait_for_missing_requests():
    a, b, c, d = [request(k, v) for k, v in zip("abcd", (150, 45, 45, None))]
    costs = {1: 15, 2: 30, 3: 46, 4: 60}
    assert choose_batch([a, b, c, d], 0, costs) == [b, c]
    assert choose_batch([a, b, c, d], 20, costs) == [b]
    assert choose_batch([a, d], 0, costs) == [a, d]
    assert choose_batch([d], 0, costs) == [d]
    assert choose_batch([], 0, costs) == []


def test_overload_keeps_late_work_and_protects_live_deadlines():
    a, b, c = [request(k, v) for k, v in zip("abc", (1, 41, 80))]
    costs = {1: 15, 2: 30, 3: 42}
    assert choose_batch([c, a, b], 10, costs) == [a, b]
    assert choose_batch([c, a, b], 90, costs) == [a, b, c]


def fake(run):
    return SimpleNamespace(select=lambda ready, now: choose_batch(ready, now, {1: 15, 2: 30, 3: 42}),
                           run=run)


def test_concurrent_submit_cancel_backpressure_and_delivery():
    q = Pi05Queue(fake(lambda batch: [r.prompt for r in batch]), max_pending=3)
    with ThreadPoolExecutor(3) as pool:
        futures = list(pool.map(q.submit, map(request, "abc")))
    with pytest.raises(Full):
        q.submit(request("d"))
    assert futures[1].cancel()
    fourth = q.submit(request("d"))
    assert q.dispatch_once(0) == 3
    assert [f.result() for f in (futures[0], futures[2], fourth)] == list("acd")
    assert q.dispatch_once(0) == 0


def test_submit_during_dispatch_is_not_blocked_and_failure_completes_futures():
    later = []

    def run(batch):
        if len(batch) == 2:
            with ThreadPoolExecutor(1) as pool:
                later.append(pool.submit(q.submit, request("next")).result(timeout=2))
            raise RuntimeError("device failure")
        return [batch[0].prompt]

    q = Pi05Queue(fake(run))
    first = [q.submit(request(k)) for k in "ab"]
    assert q.dispatch_once(0) == 2
    for future in first:
        with pytest.raises(RuntimeError, match="device failure"):
            future.result()
    assert q.dispatch_once(0) == 1
    assert later[0].result() == "next"


def test_plan_leaves_a_feasible_second_group():
    # Three first would take 42 + 15 ms. Two pairs finish in 54 ms.
    ready = [request(i, 55) for i in range(4)]
    assert choose_batch(ready, 0, {1: 15, 2: 27, 3: 42}) == ready[:2]


def test_invalid_input_does_not_fail_other_clients():
    from flash_rt.npu.models.pi05.scheduler import _InvalidRequest

    def run(batch):
        if any(r.prompt == "bad" for r in batch):
            raise _InvalidRequest("bad input")
        return [r.prompt for r in batch]

    q = Pi05Queue(fake(run))
    good, bad = [q.submit(request(k)) for k in ("ok", "bad")]
    assert q.dispatch_once(0) == 2
    assert good.result() == "ok"
    with pytest.raises(ValueError, match="bad input"):
        bad.result()


def test_cancelled_requests_notify_waiters_without_dispatch():
    from concurrent.futures import wait

    q = Pi05Queue(fake(lambda batch: pytest.fail("unexpected replay")))
    f = q.submit(request("cancel"))
    assert f.cancel()
    assert q.dispatch_once(0) == 0
    assert wait([f], timeout=0).done == {f}


def test_optional_window_ends_on_deadline_or_full_batch(monkeypatch):
    scheduler = fake(lambda batch: [r.prompt for r in batch])
    scheduler.costs_ms = {1: 15, 2: 30, 3: 42}
    q = Pi05Queue(scheduler, coalesce_ms=300)
    q.submit(request("first"))
    waits = []

    def arrive(timeout):
        waits.append(timeout)
        q.submit(request("urgent", 1))

    monkeypatch.setattr(q._changed, "wait", arrive)
    assert q.dispatch_once(0) == 2
    assert len(waits) == 1 and 0 < waits[0] <= 0.3
    for name in "abc":
        q.submit(request(name))
    assert q.dispatch_once(0) == 3
    assert len(waits) == 1


def test_window_does_not_restart_for_old_work(monkeypatch):
    from flash_rt.npu.models.pi05 import scheduler as module

    scheduler = fake(lambda batch: [r.prompt for r in batch])
    scheduler.costs_ms = {1: 15, 2: 30}
    q = Pi05Queue(scheduler, coalesce_ms=0.3)
    monkeypatch.setattr(module, "perf_counter", lambda: 0.)
    q.submit(request("old"))
    monkeypatch.setattr(module, "perf_counter", lambda: 1.)
    monkeypatch.setattr(q._changed, "wait", lambda t: pytest.fail("restarted wait"))
    assert q.dispatch_once(0) == 1


@pytest.mark.parametrize("deadline", ["soon", float("nan"), float("inf")])
def test_bad_deadline_cannot_block_other_producers(deadline):
    q = Pi05Queue(fake(lambda batch: [r.prompt for r in batch]))
    valid = q.submit(request("good"))
    with pytest.raises(ValueError, match="deadline_ms"):
        q.submit(request("bad", deadline))
    assert q.dispatch_once(0) == 1
    assert valid.result() == "good"


def test_malformed_observation_is_an_isolatable_input_error():
    from flash_rt.npu.models.pi05.scheduler import Pi05Scheduler, _InvalidRequest

    scheduler = Pi05Scheduler.__new__(Pi05Scheduler)
    scheduler.graphs = {1: object()}
    scheduler.slots = [object()]
    with pytest.raises(_InvalidRequest, match="observation"):
        scheduler.run([Pi05Request("pick", [], None)])
