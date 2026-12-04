"""ICD-10
Purpose: suggest ICD-10-CM codes by RAG: retrieve NLM candidates, LLM picks one or none.
Input:   validated diagnoses and history
Output:  ICD10Suggestion per term (code or abstain, with an audit trail)
Uses LLM: yes in rag mode; no in deterministic mode
Files:   coder.py — Icd10Coder: retrieve, select, validate, abstain
         source.py — NLM Clinical Tables client and the retrieval tools
         select_prompt.md — the candidate-selection prompt
"""

from .coder import Icd10Coder
from .source import NlmOnlineSource, get_source

__all__ = ["Icd10Coder", "NlmOnlineSource", "get_source"]
