"""icd10
Purpose: suggest ICD-10-CM codes by RAG: retrieve NLM candidates, the LLM picks one or none.
Input:   validated diagnoses and history
Output:  ICD10Suggestion per term (code or abstain, with an audit trail)
Uses LLM: yes in rag mode; no in deterministic mode
Files:   coder.py, source.py, select_prompt.md
"""

from .coder import Icd10Coder

__all__ = ["Icd10Coder"]
