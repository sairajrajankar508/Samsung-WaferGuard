"""SLA latencies, process-pool speed-up and streaming memory."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from waferguard.agent.service import build_services
from waferguard.agent.state import InvestigationState
from waferguard.config import Settings
from waferguard.evaluation.agent_eval import build_cases
from waferguard.features.polar import extract_polar_parallel
from waferguard.models.dataset import iter_wafer_batches
from waferguard.models.inference import VisionService
from waferguard.models.network import prepare_input
from waferguard.rag.index import hashing_embedder


def rss_mb() -> float:
    """Resident set size of this process (Windows and Linux, no extra dependency)."""
    import sys

    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("peak", "rss", "a", "b", "c", "d", "e", "f")
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p,
                                                   wintypes.DWORD]  # fmt: skip
        kernel.K32GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        return float(counters.rss) / 1e6
    import resource

    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1e3


def p50_p95(call: Callable[[], object], repeats: int) -> tuple[float, float]:
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def run_perf(
    settings: Settings,
    vision: VisionService | None = None,
    repeats: int = 50,
    score_limit: int = 0,
    embed_offline: bool = False,
) -> dict[str, Any]:
    out = settings.processed_dir
    vision = vision or VisionService(settings)
    services = build_services(
        settings, vision, hashing_embedder() if embed_offline else None, "perf.jsonl"
    )
    result: dict[str, Any] = {}

    def checkpoint() -> None:  # keep what was measured if a later, heavier step fails
        settings.reports_dir.mkdir(exist_ok=True)
        (settings.reports_dir / "perf.json").write_text(json.dumps(result, indent=2))

    one = vision.index.index[:1].tolist()
    result["vision_single_ms_p50"], result["vision_single_ms_p95"] = p50_p95(
        lambda: vision.analyze_ids(one), repeats
    )
    batch = torch.from_numpy(np.array(vision.maps[:256]))
    model = vision.loaded.model

    def score_batch() -> None:
        with torch.inference_mode():
            model(prepare_input(batch))

    result["batch_ms_p50"], result["batch_ms_p95"] = p50_p95(score_batch, max(repeats // 10, 2))
    result["batch_size"] = len(batch)

    cases = build_cases(settings)
    route = services.store.route(cases[0]["lot_id"])
    row = route[route["chamber_id"] == cases[0]["root_chamber"]].iloc[0]

    def cohort() -> None:
        services.store.cohort_sync(
            row["chamber_id"], row["mid_ts"], np.timedelta64(4, "h").item(), cases[0]["signature"]
        )

    result["cohort_ms_p50"], result["cohort_ms_p95"] = p50_p95(cohort, repeats)
    result["rag_ms_p50"], result["rag_ms_p95"] = p50_p95(
        lambda: services.retriever.search("edge ring focus ring wear", "ETCH", 4), repeats
    )

    async def twenty() -> list[float]:
        async def timed_case(number: int) -> float:
            case = cases[number % len(cases)]
            start = time.perf_counter()
            await services.agent.run(
                InvestigationState(
                    f"EXC-2026-1231-{number:04d}",
                    case["lot_id"],
                    vision.lot_wafers(case["lot_id"]),
                    "INSP-11",
                )  # fmt: skip
            )
            return time.perf_counter() - start

        return await asyncio.gather(*(timed_case(i) for i in range(1, 21)))

    checkpoint()
    seconds = asyncio.run(twenty())
    result["load_20_investigations_p95_s"] = float(np.percentile(seconds, 95))
    services.audit.verify_chain()

    checkpoint()
    index = vision.index.reset_index()
    n = len(index) if not score_limit else min(score_limit, len(index))
    start = time.perf_counter()
    extract_polar_parallel(out / "wafer_maps.npy", n, workers=1)
    single = time.perf_counter() - start
    start = time.perf_counter()
    extract_polar_parallel(out / "wafer_maps.npy", n)
    pooled = time.perf_counter() - start
    result |= {"polar_wafers": n, "polar_single_s": single, "polar_pool_s": pooled,
               "polar_speedup": single / max(pooled, 1e-9)}  # fmt: skip

    checkpoint()
    peak = rss_mb()
    start = time.perf_counter()
    limit = n if score_limit else min(n, 20000)
    for maps, _, _ in iter_wafer_batches(out / "wafer_maps.npy", index.head(limit), 256):
        with torch.inference_mode():
            model(prepare_input(maps))
        peak = max(peak, rss_mb())
    result |= {"stream_wafers": limit, "stream_seconds": time.perf_counter() - start,
               "stream_peak_rss_mb": peak}  # fmt: skip

    checkpoint()
    return result
