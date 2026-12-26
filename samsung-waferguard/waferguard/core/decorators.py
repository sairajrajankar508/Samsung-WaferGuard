"""circuit_breaker, immutable_audit_log and timed decorators (sync and async)."""

from __future__ import annotations

import functools
import inspect
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from contextvars import ContextVar
from enum import StrEnum
from typing import Any, cast

import structlog
from pydantic import BaseModel

from waferguard.core.audit import HashChainAuditLog, digest

log = structlog.get_logger("waferguard")

case_id_var: ContextVar[str] = ContextVar("case_id", default="-")
audit_log_var: ContextVar[HashChainAuditLog | None] = ContextVar("audit_log", default=None)
LATENCIES_MS: defaultdict[str, deque[float]] = defaultdict(lambda: deque(maxlen=1000))


class CircuitOpenError(RuntimeError):
    """Call rejected because the circuit is open."""


class BreakerState(StrEnum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_s = recovery_s
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at = 0.0
        self._state = BreakerState.CLOSED
        self._trial_running = False

    @property
    def state(self) -> BreakerState:
        with self._lock:
            if self._state is BreakerState.OPEN and self._elapsed() >= self.recovery_s:
                return BreakerState.HALF_OPEN
            return self._state

    def _elapsed(self) -> float:
        return self._clock() - self._opened_at

    def before_call(self) -> None:
        with self._lock:
            if self._state is BreakerState.OPEN:
                if self._elapsed() < self.recovery_s:
                    raise CircuitOpenError("circuit is open")
                self._state = BreakerState.HALF_OPEN
            if self._state is BreakerState.HALF_OPEN:
                if self._trial_running:
                    raise CircuitOpenError("trial call already in progress")
                self._trial_running = True

    def on_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._trial_running = False
            self._state = BreakerState.CLOSED

    def on_failure(self) -> None:
        with self._lock:
            self._failures += 1
            self._trial_running = False
            half_open = self._state is BreakerState.HALF_OPEN
            if half_open or self._failures >= self.failure_threshold:
                self._state = BreakerState.OPEN
                self._opened_at = self._clock()

    def release(self) -> None:
        """A cancelled call is neither success nor failure."""
        with self._lock:
            self._trial_running = False

    def __call__[F: Callable[..., Any]](self, func: F) -> F:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                self.before_call()
                try:
                    result = await func(*args, **kwargs)
                except Exception:
                    self.on_failure()
                    raise
                except BaseException:
                    self.release()
                    raise
                self.on_success()
                return result

            wrapper: Callable[..., Any] = async_wrapper
        else:

            @functools.wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                self.before_call()
                try:
                    result = func(*args, **kwargs)
                except Exception:
                    self.on_failure()
                    raise
                except BaseException:
                    self.release()
                    raise
                self.on_success()
                return result

            wrapper = sync_wrapper
        wrapper.breaker = self  # type: ignore[attr-defined]
        return cast(F, wrapper)


def circuit_breaker(failure_threshold: int = 3, recovery_s: float = 30.0) -> CircuitBreaker:
    return CircuitBreaker(failure_threshold, recovery_s)


def _plain(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return type(value).__name__


def immutable_audit_log[F: Callable[..., Any]](event: str) -> Callable[[F], F]:
    """Write one chained record per call to the log bound in ``audit_log_var``."""

    def decorate(func: F) -> F:
        def record(args: tuple[Any, ...], kwargs: dict[str, Any], start: float, out: Any) -> None:
            audit = audit_log_var.get()
            if audit is None:
                raise RuntimeError(f"no audit log bound; refusing to run {func.__name__} unaudited")
            bound = inspect.signature(func).bind(*args, **kwargs)
            audit.append(
                {
                    "event": event,
                    "case_id": case_id_var.get(),
                    "function": func.__name__,
                    "inputs": {k: _plain(v) for k, v in bound.arguments.items() if k != "self"},
                    "output_digest": digest(_plain(out)),
                    "duration_ms": round((time.perf_counter() - start) * 1000, 3),
                }
            )

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                start = time.perf_counter()
                try:
                    result = await func(*args, **kwargs)
                except Exception as exc:
                    record(args, kwargs, start, {"error": type(exc).__name__})
                    raise
                record(args, kwargs, start, result)
                return result

            return cast(F, async_wrapper)

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                result = func(*args, **kwargs)
            except Exception as exc:
                record(args, kwargs, start, {"error": type(exc).__name__})
                raise
            record(args, kwargs, start, result)
            return result

        return cast(F, sync_wrapper)

    return decorate


def timed[F: Callable[..., Any]](budget_ms: float) -> Callable[[F], F]:
    def decorate(func: F) -> F:
        name = func.__qualname__

        def observe(start: float) -> None:
            elapsed = (time.perf_counter() - start) * 1000
            LATENCIES_MS[name].append(elapsed)
            if elapsed > budget_ms:
                log.warning("over_budget", function=name, ms=round(elapsed, 1), budget=budget_ms)

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                start = time.perf_counter()
                try:
                    return await func(*args, **kwargs)
                finally:
                    observe(start)

            return cast(F, async_wrapper)

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                observe(start)

        return cast(F, sync_wrapper)

    return decorate
