"""One chunk per SOP / 8D section, carrying its metadata."""

from __future__ import annotations

from typing import Any

from waferguard.domain.schemas import SopHit


def chunk_documents(docs: list[dict[str, Any]]) -> list[SopHit]:
    chunks: list[SopHit] = []
    for doc in docs:
        for section in doc["sections"]:
            chunks.append(
                SopHit(
                    doc_id=section["section_id"],
                    score=0.0,
                    text=f"{doc['title']}. {section['text']}",
                    module=doc["module"],
                    signatures=section.get("signatures", []),
                    sensors=section.get("sensors", []),
                )
            )
    return chunks


def parent_id(section_id: str) -> str:
    """``SOP-ETCH-114.3`` -> ``SOP-ETCH-114``."""
    return section_id.split(".")[0]
