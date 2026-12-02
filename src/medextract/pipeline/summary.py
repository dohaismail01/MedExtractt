"""Stage 5: grounded summary (SPEC.md §3.4).

Input: the validated ExtractionResult only - the raw note is NOT passed. Output:
2-4 sentences that introduce no term absent from the structured data (asserted
by a token-overlap test). Deterministic by default; a real LLM summarizer can be
wired via prompts/summary.md without changing this contract.
"""

from __future__ import annotations

from typing import List, Optional

from ..schemas import ExtractionResult, Status


def build_summary(result: ExtractionResult) -> Optional[str]:
    parts: List[str] = []

    if result.chief_complaint:
        parts.append(f"Chief complaint: {result.chief_complaint.text}.")

    present = [s.text for s in result.symptoms if s.status == Status.PRESENT]
    if present:
        parts.append("Reported symptoms: " + ", ".join(present) + ".")

    # Status decides the wording: a denied or a relative's condition must never
    # read as something the patient has.
    def by_status(facts, statuses):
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

    # SPEC.md §3.4: 2-4 sentences. parts are in priority order; cap the tail.
    return " ".join(parts[:4]) if parts else None
