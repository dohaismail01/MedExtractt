"""service
Purpose: the pipeline. run(note) calls each engine in order:
         safety -> extraction (+repair) -> grounding -> icd10 -> reporting -> output.
         Stages after grounding see validated facts only, never the raw note
         (risk matches its word list against validated evidence spans).
Input:   a clinical note (str), optional Settings
Output:  MedExtractResponse (rich result with run metadata)
Uses LLM: yes, through extraction, icd10 and the generated summaries
"""

from __future__ import annotations

import time
from typing import Optional

from .config import Settings, settings as default_settings
from .extraction import PROMPT_ID, run_extract_validated
from .icd10 import Icd10Coder
from .llm import get_client
from .reporting import assess, generate_summaries
from .safety import validate_note
from .schemas import MedExtractResponse, RunMeta


def run(
    note: str,
    cfg: Optional[Settings] = None,
    include_icd10: bool = True,
    include_summary: bool = True,
    fallback: bool = True,
) -> MedExtractResponse:
    """Run the whole pipeline on one note and return the rich response.

    Steps: safety -> extraction + repair -> grounding -> ICD-10 -> summaries ->
    risk/urgency. fallback=False keeps every call on the primary provider
    (evaluation runs)."""
    cfg = cfg or default_settings
    t0 = time.perf_counter()

    # 1. safety: reject empty or oversized notes
    note = validate_note(note, cfg.max_note_bytes)

    # 2-3. extraction (+repair) and grounding: one LLM call, schema check, at most
    # 2 repair calls, then every fact is checked against the note (grounding engine)
    client = get_client(cfg, fallback=fallback)
    outcome = run_extract_validated(note, client, cfg)  # may raise ExtractionFailed
    result = outcome.grounding.result

    # 4. icd10: retrieve NLM candidates, LLM picks one or none (reuses the client)
    icd10_codes, tool_calls = [], 0
    if include_icd10:
        icd10_codes, tool_calls = Icd10Coder(cfg=cfg, client=client).code_result(result)

    # 5. reporting: summaries from validated facts only (LLM-generated with
    # citations, or the template) and deterministic risk / urgency
    summary = patient_summary = summary_detail = None
    if include_summary:
        summary, patient_summary, summary_detail = generate_summaries(result, client, cfg)
    risk_indicators, urgency = assess(result)

    # 6. output: the rich response with run metadata
    meta = RunMeta(
        answered_by=getattr(client, "answered_by", []),
        fallback_calls=getattr(client, "fallback_calls", 0),
        dropped_facts=outcome.grounding.dropped_terms,
        prompt_version=PROMPT_ID,  # kept for report compatibility
        model=cfg.model,
        repair_attempts=outcome.repair_attempts,
        unsupported_dropped=outcome.grounding.unsupported_dropped,
        incoherent_dropped=outcome.grounding.incoherent_dropped,
        icd10_tool_calls=tool_calls,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        summary_mode=summary_detail.mode if summary_detail else None,
    )
    return MedExtractResponse(
        **result.model_dump(),
        summary=summary,
        patient_summary=patient_summary,
        summary_detail=summary_detail,
        risk_indicators=risk_indicators,
        urgency=urgency,
        icd10_codes=icd10_codes,
        meta=meta,
    )
