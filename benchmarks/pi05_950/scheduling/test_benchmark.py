"""Exercise arrival and deadline accounting with a deterministic CPU clock."""
import numpy as np
import pytest

from benchmark import edf, fcfs, replay, save, summarize


def simulate(case, n, select=fcfs):
    elapsed = 0.

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    def run(batch):
        advance(0.015)
        return [req.id for req in batch]

    frames = [("", {}, None, None)] * n
    return replay(case, frames, None, select, run=run, clock=lambda: elapsed, wait=advance)


def test_fixed_rate_accounts_for_arrivals_during_service_and_idle_time():
    heavy, _ = simulate("interval10", 4)
    light, _ = simulate("interval25", 4)
    assert [r["arrival_ms"] for r in heavy] == [0, 10, 20, 30]
    assert [r["queue_ms"] for r in heavy] == pytest.approx([0, 5, 10, 15])
    assert [r["queue_ms"] for r in light] == pytest.approx([0] * 4)


def test_closed_refills_completed_slots_while_bursts_drain():
    def pair(ready, now_ms):
        return ready[:2]

    closed, _ = simulate("closed4", 7, pair)
    burst, _ = simulate("burst4", 7, pair)
    assert closed[4]["arrival_ms"] == closed[0]["finish_ms"]
    assert burst[4]["arrival_ms"] == burst[3]["finish_ms"]
    assert closed[0]["finish_ms"] == closed[1]["finish_ms"]
    assert summarize(closed)["batch_counts"] == {"2": 3, "1": 1}


def test_mixed_deadlines_and_request_identity_after_reordering():
    fifo, _ = simulate("mixed8", 14)
    urgent, outputs = simulate("mixed8", 14, edf)
    assert [urgent[i]["id"] for i in (0, 1, 8, 9)] == [6, 7, 12, 13]
    assert outputs == {i: i for i in range(14)}
    assert summarize(fifo)["by_budget_ms"]["45"]["missed"] == 4
    assert summarize(urgent)["missed"] == 0


def test_reference_detects_signed_zero_changes_by_request_id(tmp_path):
    rows, _ = simulate("burst1", 2)
    outputs = {i: dict(raw_actions=np.zeros(1), actions=np.zeros(1)) for i in (1, 0)}
    save(tmp_path, "burst1", rows, outputs, None)
    other = tmp_path / "other"
    other.mkdir()
    outputs[1]["raw_actions"][0] = -0.
    with pytest.raises(AssertionError, match="bit mismatch"):
        save(other, "burst1", rows, outputs, tmp_path)
