"""Stage 1: extraction. One LLM call with extraction/prompt.md; returns raw text.
Parsing and checking are the grounding engine's job (grounding/validate.py)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from ..core.config import Settings
from ..llm.client import LLMClient

_DIR = Path(__file__).resolve().parent
_SYSTEM = "You output only valid JSON. No markdown, no commentary."

# Only one extraction prompt exists. The label is still reported as
# "prompt_version" in /health and run metadata, kept for report compatibility.
PROMPT_ID = "final"


@lru_cache
def load_prompt(name: str) -> str:
    """Read a prompt file from this folder (prompt.md or repair_prompt.md)."""
    return (_DIR / name).read_text(encoding="utf-8")


def run_extract(note: str, client: LLMClient, cfg: Settings) -> str:
    prompt = load_prompt("prompt.md").replace("{note}", note)
    return client.complete(_SYSTEM, prompt)
