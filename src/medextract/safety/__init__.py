"""Safety
Purpose: reject empty or oversized notes, mask identifiers, keep note text out of logs.
Input:   the raw note text
Output:  the checked (optionally masked) note
Uses LLM: no
Files:   safety.py — validate_note, redact_phi, LogSafeNote, the disclaimer
"""

from .safety import DISCLAIMER, NoteValidationError, redact_phi, validate_note

__all__ = ["DISCLAIMER", "NoteValidationError", "redact_phi", "validate_note"]
