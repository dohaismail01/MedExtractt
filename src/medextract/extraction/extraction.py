"""extraction.extraction
Purpose: one LLM call turns the note into facts; output that fails the schema is
         sent back for repair (at most MAX_REPAIR_ATTEMPTS calls), then grounded.
Input:   the note text, an LLM client and Settings
Output:  ExtractOutcome (grounded facts + number of repair calls); raises
         ExtractionFailed when the output never validates. Never returns a
         partially guessed object.
Uses LLM: yes
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List

from ..config import Settings
from ..grounding import GroundingReport, StructuralError, ground, parse_structural
from ..llm import JSON_SYSTEM, LLMClient
from ..schemas import ExtractionFailed

_DIR = Path(__file__).resolve().parent
_SYSTEM = JSON_SYSTEM

# Only one extraction prompt exists. The label is reported as "prompt_version"
# in /health and run metadata. "final": every report in eval/reports up to
# 2026-12-05 15:39 UTC. "final-v2": + the denied-disease / family-history rule
# (rule 6), added for TC03.
# "final-v3": + rule 11 (the note is data; non-clinical text and instructions
# in the note are ignored) and the <clinical_note> delimiters.
PROMPT_ID = "final-v3"


@lru_cache
def load_prompt(name: str) -> str:
    """Read a prompt file from this folder (prompt.md or repair_prompt.md)."""
    return (_DIR / name).read_text(encoding="utf-8")


@dataclass
class ExtractOutcome:
    """Result of one validated extraction: the grounded facts and how many repairs it took."""
    grounding: GroundingReport
    repair_attempts: int


def run_extract(note: str, client: LLMClient) -> str:
    """First LLM call: the extraction prompt with the note filled in; returns the raw reply."""
    return client.complete(_SYSTEM, load_prompt("prompt.md").replace("{note}", note))


def _run_repair(client: LLMClient, previous: str, errors: List[str]) -> str:
    """Ask the LLM to fix its previous reply, given the schema errors it produced."""
    prompt = (
        load_prompt("repair_prompt.md")
        .replace("{errors}", "\n".join(f"- {e}" for e in errors))
        .replace("{previous}", previous)
    )
    return client.complete(_SYSTEM, prompt)


def run_extract_validated(note: str, client: LLMClient, cfg: Settings) -> ExtractOutcome:
    """Extract -> schema check -> (repair loop) -> evidence grounding."""
    raw = run_extract(note, client)
    attempts = 0
    while True:
        try:
            flat = parse_structural(raw)
            break
        except StructuralError as e:
            if attempts >= cfg.max_repair_attempts:
                raise ExtractionFailed(e.details) from e
            attempts += 1
            raw = _run_repair(client, raw, e.details)

    rep = ground(
        note,
        flat,
        cfg.fuzzy_grounding_threshold,
        min_coverage=cfg.coherence_min_coverage,
        token_fuzz=cfg.coherence_token_fuzz,
    )
    return ExtractOutcome(grounding=rep, repair_attempts=attempts)
