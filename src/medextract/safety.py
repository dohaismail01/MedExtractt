"""safety
Purpose: reject empty or oversized notes; the disclaimer shown by /health and the UI.
         Note text is never logged.
Input:   the raw note text
Output:  the checked note, or NoteValidationError
Uses LLM: no
"""

from __future__ import annotations

DISCLAIMER = "Suggestions for clinician review. Not a diagnostic or triage tool."


class NoteValidationError(ValueError):
    """Raised when an input note fails validation."""


def validate_note(note: str, max_bytes: int) -> str:
    """Reject an empty note or one over ``max_bytes`` (UTF-8); return it as a string."""
    if note is None or not str(note).strip():
        raise NoteValidationError("note is empty")
    n = str(note)
    if len(n.encode("utf-8")) > max_bytes:
        raise NoteValidationError(f"note exceeds max size ({max_bytes} bytes)")
    return n
