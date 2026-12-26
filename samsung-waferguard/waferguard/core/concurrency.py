"""Process-pool and async bridges."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from concurrent.futures import Executor, ProcessPoolExecutor
from functools import partial
from itertools import repeat
from pathlib import Path


def spans(n: int, chunk: int) -> list[tuple[int, int]]:
    return [(i, min(i + chunk, n)) for i in range(0, n, chunk)]


def default_workers() -> int:
    return min(os.cpu_count() or 1, 4)  # each worker costs RAM; 4 is safe on small machines


def map_spans[T](
    func: Callable[[Path, tuple[int, int]], T],
    path: Path,
    n: int,
    chunk: int = 4096,
    workers: int | None = None,
) -> list[T]:
    """Run ``func(path, span)`` over row spans; workers re-open the memmap themselves."""
    parts = spans(n, chunk)
    workers = default_workers() if workers is None else workers
    if workers <= 1:
        return [func(path, span) for span in parts]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(func, repeat(path), parts))


async def run_cpu[T](pool: Executor | None, func: Callable[..., T], *args: object) -> T:
    return await asyncio.get_running_loop().run_in_executor(pool, partial(func, *args))
