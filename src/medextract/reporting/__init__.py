"""reporting
Purpose: build the summaries and risk / urgency from validated facts.
Input:   validated facts (ExtractionResult)
Output:  clinician + patient (EN/AR) summaries, risk words and an urgency level
Uses LLM: yes for generated summaries (summary_mode=llm); risk / urgency and
          the template summary use none
Files:   report.py, risk_lexicon.json, summary.py, summary_prompt.md
"""

from .report import assess, build_summary
from .summary import generate_summaries

__all__ = ["assess", "build_summary", "generate_summaries"]
