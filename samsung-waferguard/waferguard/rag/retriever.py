"""Hybrid retrieval with module filtering, and the ID index used by the citation validator."""

from __future__ import annotations

import numpy as np

from waferguard.core.decorators import circuit_breaker, timed
from waferguard.domain.schemas import SopHit
from waferguard.rag.chunker import parent_id
from waferguard.rag.index import HybridIndex, tokenize


class HybridRetriever:
    def __init__(self, index: HybridIndex, dense_weight: float = 0.6) -> None:
        self.index = index
        self.dense_weight = dense_weight

    @timed(150)
    @circuit_breaker(failure_threshold=3, recovery_s=30)
    def search(self, query: str, module: str | None = None, k: int = 4) -> list[SopHit]:
        chunks = self.index.chunks
        total = len(chunks)
        scores, order = self.index.dense.search(self.index.embed([query]), total)
        dense = np.zeros(total)
        dense[order[0]] = scores[0]
        sparse = np.asarray(self.index.sparse.get_scores(tokenize(query)), dtype=float)
        if sparse.max() > 0:
            sparse = sparse / sparse.max()
        combined = self.dense_weight * dense + (1 - self.dense_weight) * sparse
        if module:
            allowed = np.array([c.module in {module, "GEN"} for c in chunks])
            combined = np.where(allowed, combined, -np.inf)
        best = np.argsort(-combined)[:k]
        return [
            chunks[i].model_copy(update={"score": round(float(combined[i]), 4)})
            for i in best
            if np.isfinite(combined[i])
        ]

    def lookup(self, doc_id: str) -> list[SopHit]:
        """All sections of a document, or the single section with that ID."""
        return [c for c in self.index.chunks if c.doc_id == doc_id or parent_id(c.doc_id) == doc_id]
