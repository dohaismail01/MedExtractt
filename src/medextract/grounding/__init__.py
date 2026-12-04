"""Grounding
Purpose: parse the model's JSON into the schema and drop facts not backed by the note.
Input:   the note and the model's raw output
Output:  GroundingReport (validated facts + counts of dropped facts)
Uses LLM: no
Files:   validate.py — schema parsing, evidence location and coherence checks
"""

from .validate import GroundingReport, StructuralError, coherence, ground, parse_structural

__all__ = ["GroundingReport", "StructuralError", "coherence", "ground", "parse_structural"]
