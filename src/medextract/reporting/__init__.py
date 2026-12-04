"""reporting
Purpose: build the summary and risk / urgency from validated facts, without an LLM.
Input:   validated facts (ExtractionResult)
Output:  summary text, risk words and an urgency level
Uses LLM: no
Files:   report.py, risk_lexicon.json
"""

from .report import assess, build_summary

__all__ = ["assess", "build_summary"]
