"""Append-only, hash-chained JSONL audit log."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GENESIS = "0" * 64


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def digest(value: Any) -> str:
    """Stable SHA-256 of any JSON-serialisable value."""
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


class AuditChainError(RuntimeError):
    """Raised when the audit log has been edited, reordered or truncated mid-file."""


class HashChainAuditLog:
    """Each record stores ``hash = SHA-256(prev_hash + payload)``.

    Note: removing records from the *end* of a file cannot be detected from the file alone;
    compare ``head`` with a value stored elsewhere to cover that case.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.head = self.verify_chain()

    def append(self, record: dict[str, Any]) -> str:
        with self._lock:
            payload = {
                "timestamp": datetime.now(UTC).isoformat(),
                **json.loads(json.dumps(record, default=str)),
                "prev_hash": self.head,
            }
            record_hash = hashlib.sha256((self.head + _canonical(payload)).encode()).hexdigest()
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(_canonical({**payload, "hash": record_hash}) + "\n")
            self.head = record_hash
            return record_hash

    def verify_chain(self) -> str:
        """Return the head hash; raise ``AuditChainError`` on any tampering."""
        previous = GENESIS
        if not self.path.exists():
            return previous
        with self.path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                try:
                    record = json.loads(line)
                    stored = record.pop("hash")
                except (json.JSONDecodeError, KeyError, AttributeError) as exc:
                    raise AuditChainError(f"line {number}: unreadable record") from exc
                expected = hashlib.sha256((previous + _canonical(record)).encode()).hexdigest()
                if record.get("prev_hash") != previous or stored != expected:
                    raise AuditChainError(f"line {number}: hash mismatch")
                previous = stored
        return previous
