"""Dense (FAISS inner product on L2-normalised vectors) + BM25 index."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any

import faiss
import numpy as np
import numpy.typing as npt
from rank_bm25 import BM25Okapi

from waferguard.config import Settings
from waferguard.data.sop_corpus import ensure_corpus
from waferguard.domain.schemas import SopHit
from waferguard.rag.chunker import chunk_documents

Embedder = Callable[[Sequence[str]], npt.NDArray[np.float32]]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def sentence_embedder(model_name: str) -> Embedder:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")

    def embed(texts: Sequence[str]) -> npt.NDArray[np.float32]:
        vectors = model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    return embed


def hashing_embedder(dim: int = 256) -> Embedder:
    """Deterministic offline embedder used by tests."""

    def embed(texts: Sequence[str]) -> npt.NDArray[np.float32]:
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                out[row, sum(ord(c) * 31**i for i, c in enumerate(token)) % dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)

    return embed


class HybridIndex:
    def __init__(self, chunks: list[SopHit], embed: Embedder) -> None:
        self.chunks = chunks
        self.embed = embed
        vectors = embed([chunk.text for chunk in chunks])
        self.dense = faiss.IndexFlatIP(vectors.shape[1])
        self.dense.add(vectors)
        self.sparse = BM25Okapi([tokenize(chunk.text) for chunk in chunks])


def build_index(settings: Settings, embed: Embedder | None = None) -> HybridIndex:
    docs: list[dict[str, Any]] = ensure_corpus(settings.sop_path)
    index = HybridIndex(chunk_documents(docs), embed or sentence_embedder(settings.embed_model))
    out = settings.artifacts_dir / "index"
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index.dense, str(out / "sop.faiss"))
    (out / "chunks.json").write_text(
        json.dumps([chunk.model_dump() for chunk in index.chunks]), encoding="utf-8"
    )
    return index
