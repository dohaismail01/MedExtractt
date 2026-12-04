"""Extraction
Purpose: turn the note into facts with one LLM call; repair output that fails the schema.
Input:   the note text
Output:  ExtractOutcome (grounded facts + number of repair calls)
Uses LLM: yes
Files:   extract.py — the extraction call (loads prompt.md)
         repair.py — schema check, bounded repair loop (repair_prompt.md), then grounding
         prompt.md — the extraction prompt
         repair_prompt.md — the repair prompt
"""

from .extract import run_extract
from .repair import ExtractOutcome, run_extract_validated

__all__ = ["run_extract", "run_extract_validated", "ExtractOutcome"]
