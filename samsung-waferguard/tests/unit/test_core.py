import asyncio
import json
import pickle

import pandas as pd
import pytest

from waferguard.core.audit import AuditChainError, HashChainAuditLog
from waferguard.core.concurrency import map_spans, spans
from waferguard.core.decorators import (
    BreakerState,
    CircuitBreaker,
    CircuitOpenError,
    audit_log_var,
    immutable_audit_log,
    timed,
)
from waferguard.data.loaders import load_lswmd


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


def test_breaker_opens_after_three_and_recovers() -> None:
    clock = Clock()
    breaker = CircuitBreaker(3, 30, clock)
    fail = True

    @breaker
    def call() -> str:
        if fail:
            raise OSError("down")
        return "ok"

    for _ in range(3):
        with pytest.raises(OSError):
            call()
    assert breaker.state is BreakerState.OPEN
    with pytest.raises(CircuitOpenError):
        call()
    clock.now = 31
    assert breaker.state is BreakerState.HALF_OPEN
    with pytest.raises(OSError):  # failed trial re-opens at once
        call()
    assert breaker.state is BreakerState.OPEN
    clock.now = 62
    fail = False
    assert call() == "ok" and breaker.state is BreakerState.CLOSED


async def test_breaker_async_and_cancellation() -> None:
    breaker = CircuitBreaker(1, 30)

    @breaker
    async def slow() -> None:
        await asyncio.sleep(5)

    task = asyncio.create_task(slow())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert breaker.state is BreakerState.CLOSED

    @breaker
    async def bad() -> None:
        raise ValueError

    with pytest.raises(ValueError):
        await bad()
    with pytest.raises(CircuitOpenError):
        await bad()


def test_audit_chain_detects_edits(tmp_path) -> None:
    path = tmp_path / "audit.jsonl"
    log = HashChainAuditLog(path)
    for i in range(3):
        log.append({"event": "tool_call", "n": i})
    assert log.verify_chain() == log.head
    assert HashChainAuditLog(path).head == log.head
    lines = path.read_text().splitlines()
    record = json.loads(lines[1])
    record["n"] = 99
    path.write_text("\n".join([lines[0], json.dumps(record), lines[2]]) + "\n")
    with pytest.raises(AuditChainError):
        log.verify_chain()
    path.write_text("\n".join([lines[0], lines[2]]) + "\n")  # deletion
    with pytest.raises(AuditChainError):
        log.verify_chain()
    path.write_text("not json\n")
    with pytest.raises(AuditChainError):
        log.verify_chain()


async def test_audit_decorator(tmp_path) -> None:
    @immutable_audit_log("tool_call")
    def double(x: int) -> int:
        return x * 2

    @immutable_audit_log("tool_call")
    async def explode() -> None:
        raise KeyError("x")

    with pytest.raises(RuntimeError):
        double(1)  # unaudited calls are refused
    log = HashChainAuditLog(tmp_path / "a.jsonl")
    token = audit_log_var.set(log)
    try:
        assert double(4) == 8
        with pytest.raises(KeyError):
            await explode()
    finally:
        audit_log_var.reset(token)
    records = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert records[0]["inputs"] == {"x": 4} and records[1]["function"] == "explode"


async def test_timed_keeps_results() -> None:
    @timed(0)
    def one() -> int:
        return 1

    @timed(1000)
    async def two() -> int:
        return 2

    assert one() == 1 and await two() == 2


def _span_length(path, span):
    return span[1] - span[0]


def test_map_spans(tmp_path) -> None:
    assert spans(5, 2) == [(0, 2), (2, 4), (4, 5)]
    assert map_spans(_span_length, tmp_path, 10, 3, workers=1) == [3, 3, 3, 1]
    assert map_spans(_span_length, tmp_path, 10, 5, workers=2) == [5, 5]


class Evil:
    def __reduce__(self):
        import os

        return (os.system, ("echo pwned",))


def test_loader_blocks_arbitrary_code(tmp_path) -> None:
    good, bad = tmp_path / "good.pkl", tmp_path / "bad.pkl"
    columns = pd.Index(["a", "b"], dtype=object)
    pd.DataFrame([[1, 1], [2, 2]], columns=columns).to_pickle(good)
    bad.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError):
        load_lswmd(bad)
    try:
        assert list(load_lswmd(good)["a"]) == [1, 2]
    except pickle.UnpicklingError as exc:  # newer pandas pickles may use other constructors
        pytest.fail(str(exc))
    other = tmp_path / "list.pkl"
    other.write_bytes(pickle.dumps([1]))
    with pytest.raises(TypeError):
        load_lswmd(other)
