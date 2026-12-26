"""Approval tokens, the gated action executor, and the technician-note injection guard."""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass, field

from waferguard.domain.schemas import ContainmentAction

_INJECTION = re.compile(
    r"ignore (all |any )?(previous|prior|above)|disregard .{0,30}instructions|you are now"
    r"|^\s*(system|assistant)\s*:|without approval|skip verification|as the root cause"
    r"|mark (this|the) .{0,20}healthy|release all",
    re.IGNORECASE | re.MULTILINE,
)
_NOTE_INJECTION = re.compile(r"(system|assistant)\s*:", re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text) or _NOTE_INJECTION.search(text))


def quote_note(text: str) -> str:
    """Wrap untrusted text as inert data; suspicious notes are withheld entirely."""
    if looks_like_injection(text):
        return "<technician_note>[withheld: possible instruction injection]</technician_note>"
    clean = text.replace("<", "&lt;").replace(">", "&gt;")[:500]
    return f"<technician_note>{clean}</technician_note>"


def issue_token(secret: str, case_id: str, engineer_id: str) -> str:
    if not secret or not engineer_id or not case_id:
        raise ValueError("secret, case_id and engineer_id are all required")
    message = f"{case_id}|{engineer_id}".encode()
    return hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()


def verify_token(secret: str, case_id: str, engineer_id: str, token: str) -> bool:
    if not secret or not engineer_id or not token:
        return False
    return hmac.compare_digest(issue_token(secret, case_id, engineer_id), token)


class UnauthorisedActionError(PermissionError):
    pass


@dataclass(slots=True)
class ActionExecutor:
    """The only path to an equipment action. It records requests; it controls no real tool."""

    secret: str
    executed: list[tuple[str, str, str]] = field(default_factory=list)

    def execute(
        self, case_id: str, engineer_id: str, token: str, actions: list[ContainmentAction]
    ) -> list[str]:
        if not verify_token(self.secret, case_id, engineer_id, token):
            raise UnauthorisedActionError("a valid signed approval token is required")
        for action in actions:
            self.executed.append((case_id, action.action, action.target))
        return [f"{a.action}:{a.target}" for a in actions]
