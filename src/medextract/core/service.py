"""The pipeline: run(note) is what the API, CLI and eval scripts call.

Read top to bottom, run() calls each engine in order:
safety -> extraction (+repair) -> grounding -> icd10 -> reporting -> output.
Stages after grounding read validated facts only; they never see the raw note
(except risk, which matches its word list against validated evidence spans).
"""

from __future__ import annotations

import time
from typing import Optional

from ..extraction.extract import PROMPT_ID
from ..extraction.repair import run_extract_validated
from ..icd10.coder import Icd10Coder
from ..llm.client import get_client
from ..reporting.risk import assess
from ..reporting.summary import build_summary
from ..safety.safety import redact_phi, validate_note
from .config import Settings, settings as default_settings
from .schemas import MedExtractResponse, RunMeta


def run(
    note: str,
    cfg: Optional[Settings] = None,
    include_icd10: bool = True,
    include_summary: bool = True,
) -> MedExtractResponse:
    cfg = cfg or default_settings
    t0 = time.perf_counter()

    # 1. safety: reject empty or oversized notes; optionally mask identifiers
    note = validate_note(note, cfg.max_note_bytes)
    if cfg.redact_input:
        note, _ = redact_phi(note)

    # 2-3. extraction (+repair) and grounding: one LLM call, schema check, at most
    # 2 repair calls, then every fact is checked against the note (grounding engine)
    client = get_client(cfg)
    outcome = run_extract_validated(note, client, cfg)  # may raise ExtractionFailed
    result = outcome.grounding.result

    # 4. icd10: retrieve NLM candidates, LLM picks one or none (reuses the client)
    icd10_codes, tool_calls = [], 0
    if include_icd10:
        icd10_codes, tool_calls = Icd10Coder(cfg=cfg, client=client).code_result(result)

    # 5. reporting: deterministic summary and risk / urgency
    summary = build_summary(result) if include_summary else None
    risk_indicators, urgency = assess(result)

    # 6. output: the rich response with run metadata
    meta = RunMeta(
        prompt_version=PROMPT_ID,  # kept for report compatibility
        model=cfg.model,
        repair_attempts=outcome.repair_attempts,
        unsupported_dropped=outcome.grounding.unsupported_dropped,
        incoherent_dropped=outcome.grounding.incoherent_dropped,
        icd10_tool_calls=tool_calls,
        latency_ms=int((time.perf_counter() - t0) * 1000),
    )
    return MedExtractResponse(
        **result.model_dump(),
        summary=summary,
        risk_indicators=risk_indicators,
        urgency=urgency,
        icd10_codes=icd10_codes,
        meta=meta,
    )
