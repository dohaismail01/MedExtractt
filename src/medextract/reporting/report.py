"""reporting.report
Purpose: a template summary and word-list risk / urgency, built only from
         validated facts. Not triage: urgency reflects the note's wording.
Input:   ExtractionResult (validated facts; the raw note is never passed)
Output:  summary text (or None), risk indicators and an urgency level
Uses LLM: no
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..schemas import Evidence, ExtractionResult, RiskIndicator, Status, Urgency


# ---- summary ----
def build_summary(result: ExtractionResult) -> Optional[str]:
    """Deterministic clinician summary built from the validated facts by status
    (present, denied, history, family history); None if there is nothing to say."""
    parts: List[str] = []

    if result.chief_complaint:
        parts.append(f"Chief complaint: {result.chief_complaint.text}.")

    present = [s.text for s in result.symptoms if s.status == Status.PRESENT]
    if present:
        parts.append("Reported symptoms: " + ", ".join(present) + ".")

    # Status decides the wording: a denied or a relative's condition must never
    # read as something the patient has.
    def by_status(facts, statuses):
        """Texts of the facts whose status is in ``statuses``."""
        return [f.text for f in facts if f.status in statuses]

    denied = by_status(list(result.symptoms) + list(result.diagnosis)
                       + list(result.medical_history), {Status.NEGATED})
    if denied:
        parts.append("Explicitly denied: " + ", ".join(dict.fromkeys(denied)) + ".")

    dx = by_status(result.diagnosis, {Status.PRESENT, Status.HISTORICAL})
    if dx:
        parts.append("Documented diagnoses: " + ", ".join(dx) + ".")

    possible = by_status(result.diagnosis, {Status.UNCERTAIN})
    if possible:
        parts.append("Possible (uncertain): " + ", ".join(possible) + ".")

    hx = by_status(result.medical_history,
                   {Status.PRESENT, Status.HISTORICAL, Status.UNCERTAIN})
    if hx:
        parts.append("History: " + ", ".join(hx) + ".")

    fam = by_status(list(result.diagnosis) + list(result.medical_history),
                    {Status.FAMILY_HISTORY})
    if fam:
        parts.append("Family history: " + ", ".join(dict.fromkeys(fam)) + ".")

    if result.medications:
        parts.append("Medications: " + ", ".join(m.name for m in result.medications) + ".")

    if result.procedures:
        parts.append("Procedures: " + ", ".join(p.text for p in result.procedures) + ".")

    if result.follow_up:
        parts.append(f"Plan/follow-up: {result.follow_up}")

    # 2-4 sentences. parts are in priority order; cap the tail.
    return " ".join(parts[:4]) if parts else None


# ---- risk / urgency ----
# A word list (risk_lexicon.json) is matched against the evidence of present facts.
_LEXICON_PATH = Path(__file__).resolve().parent / "risk_lexicon.json"


@lru_cache
def _lexicon() -> Dict[str, List[str]]:
    """The risk-term lists (high_acuity, moderate) from the JSON lexicon."""
    return json.loads(_LEXICON_PATH.read_text(encoding="utf-8"))

# Rule table: urgency as a function of matched-category counts. Auditable.
def _urgency_rule(high: int, moderate: int, has_content: bool) -> Optional[Urgency]:
    """Any high-acuity term -> urgent; any moderate term -> elevated; else routine
    (or None when the note gave no facts)."""
    if high >= 1:
        return "urgent"
    if moderate >= 1:
        return "elevated"
    return "routine" if has_content else None


def _present_spans(result: ExtractionResult) -> List[Evidence]:
    """Evidence spans of present facts only; denied or past findings never raise urgency."""
    spans: List[Evidence] = []
    if result.chief_complaint and result.chief_complaint.status == Status.PRESENT:
        spans.append(result.chief_complaint.evidence)
    for group in (result.symptoms, result.diagnosis, result.procedures):
        spans.extend(f.evidence for f in group if f.status == Status.PRESENT)
    return spans


def assess(result: ExtractionResult) -> Tuple[List[RiskIndicator], Optional[Urgency]]:
    """Risk indicators (each lexicon term found once, with its note offsets) and
    the urgency level derived from them."""
    lex = _lexicon()
    spans = _present_spans(result)
    indicators: List[RiskIndicator] = []
    seen = set()
    high = moderate = 0

    for category, terms in (("high_acuity", lex["high_acuity"]),
                            ("moderate", lex["moderate"])):
        for span in spans:
            low = span.text.lower()
            for term in terms:
                if term in low and term not in seen:
                    seen.add(term)
                    # offset the term within the note using the span's base offset
                    start = end = None
                    if span.start is not None:
                        idx = low.index(term)
                        start = span.start + idx
                        end = start + len(term)
                    indicators.append(
                        RiskIndicator(term=term, evidence=Evidence(text=term, start=start, end=end))
                    )
                    if category == "high_acuity":
                        high += 1
                    else:
                        moderate += 1

    has_content = bool(
        result.chief_complaint or result.symptoms or result.diagnosis
        or result.medical_history or result.medications or result.procedures
    )
    return indicators, _urgency_rule(high, moderate, has_content)
