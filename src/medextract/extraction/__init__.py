"""extraction
Purpose: turn the note into facts with one LLM call; repair output that fails the schema.
Input:   the note text
Output:  ExtractOutcome (grounded facts + number of repair calls)
Uses LLM: yes
Files:   extraction.py, prompt.md, repair_prompt.md
"""

from .extraction import PROMPT_ID, ExtractOutcome, run_extract_validated

__all__ = ["PROMPT_ID", "ExtractOutcome", "run_extract_validated"]
