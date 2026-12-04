"""Reporting
Purpose: build the summary and risk / urgency from validated facts, without an LLM.
Input:   validated facts (ExtractionResult)
Output:  summary text, risk words and an urgency level
Uses LLM: no
Files:   summary.py — template summary worded by status
         risk.py — word-list risk and urgency rules
         risk_lexicon.json — the risk word list
"""

from .risk import assess
from .summary import build_summary

__all__ = ["assess", "build_summary"]
