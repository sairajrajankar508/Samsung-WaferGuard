"""50 labelled queries, Recall@3. The queries are templated from the synthetic corpus."""

from __future__ import annotations

import json

import numpy as np

from waferguard.config import Settings
from waferguard.data.sop_corpus import FAULTS
from waferguard.rag.chunker import parent_id
from waferguard.rag.index import Embedder, build_index
from waferguard.rag.retriever import HybridRetriever

PHRASES: dict[str, list[str]] = {
    "Edge-Ring": ["edge ring after poly etch RF instability", "full ring of bad dies at the rim",
                  "focus ring worn out, outer dies failing all around",
                  "forward power noisy and high RF hours, edge dies fail",
                  "how to check focus ring wear", "rim failures on many wafers after etch",
                  "edge etch rate non-uniformity limit", "outer band failures plasma etcher",
                  "what action for edge ring excursion"],
    "Edge-Loc": ["partial arc of failures on one side of the edge", "one-sided edge cluster etch",
                 "focus ring seating problem", "localised edge loss with reflected power drift",
                 "crescent shaped failing region at rim", "uneven ring erosion symptoms",
                 "edge arc defect containment", "reflected RF power rising edge arc"],
    "Center": ["failing blob in wafer centre", "showerhead temperature drifting CVD",
               "middle of wafer dies fail after deposition",
               "pressure step after PM and centre fail",
               "centre uniformity problem thermal", "when to inspect the showerhead",
               "central spot defect containment", "CVD chamber heat issue centre dies"],
    "Donut": ["ring at mid radius not at edge", "bake plate zone temperature mismatch",
              "hotplate middle zone reading high", "donut pattern after lithography",
              "annular failures litho bake", "plate calibration limit zone delta",
              "doughnut shaped defect action", "mid radius annulus lithography track"],
    "Scratch": ["thin line of failing dies", "polishing head downforce spikes",
                "wafer handling robot vibration", "linear defect after CMP",
                "streak across the wafer", "retaining ring inspection for scratches",
                "end effector shaking damages wafers", "scratch excursion containment"],
    "Loc": ["small local cluster of bad dies", "particles after preventive maintenance",
            "poor seasoning pressure spikes", "cluster failures right after dry clean",
            "particle burst within hours of PM", "repeat seasoning procedure when",
            "isolated patch of failing dies chamber restart", "post PM particle control",
            "local defect pressure excursion"],
}  # fmt: skip


def labelled_queries() -> list[dict[str, str]]:
    return [{"query": q, "signature": s} for s, queries in PHRASES.items() for q in queries]


def run_rag_eval(settings: Settings, embed: Embedder | None = None) -> dict[str, float]:
    """A hit is relevant when its document is tagged with the query's signature."""
    index = build_index(settings, embed)
    retriever = HybridRetriever(index)
    relevant: dict[str, set[str]] = {s: set() for s in FAULTS}
    for chunk in index.chunks:
        for signature in chunk.signatures:
            relevant.setdefault(signature, set()).add(parent_id(chunk.doc_id))
    settings.eval_dir.mkdir(exist_ok=True)
    queries = labelled_queries()
    (settings.eval_dir / "sop_queries.jsonl").write_text(
        "".join(json.dumps(q) + "\n" for q in queries)
    )
    hit3, precision, latency = [], [], []
    import time

    for item in queries:
        start = time.perf_counter()
        docs = [parent_id(h.doc_id) for h in retriever.search(item["query"], None, 3)]
        latency.append((time.perf_counter() - start) * 1000)
        good = [d in relevant[item["signature"]] for d in docs]
        hit3.append(any(good))
        precision.append(sum(good) / max(len(good), 1))
    result = {"queries": float(len(queries)), "recall_at_3": float(np.mean(hit3)),
              "precision_at_3": float(np.mean(precision)),
              "p95_ms": float(np.percentile(latency, 95))}  # fmt: skip
    settings.reports_dir.mkdir(exist_ok=True)
    (settings.reports_dir / "rag_metrics.json").write_text(json.dumps(result, indent=2))
    return result
