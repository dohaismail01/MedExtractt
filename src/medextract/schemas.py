"""schemas
Purpose: the data models every stage passes around, and to_brief(), which flattens
         the rich result into the JSON of POST /extract.
Input:   -
Output:  Pydantic models; to_brief() -> dict
Uses LLM: no
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class Status(str, Enum):
    """How a fact applies to the patient. Only present/historical/uncertain facts
    appear in the flat lists or get an ICD-10 code."""
    PRESENT = "present"
    NEGATED = "negated"
    HISTORICAL = "historical"
    FAMILY_HISTORY = "family_history"
    UNCERTAIN = "uncertain"


Urgency = Literal["routine", "elevated", "urgent"]
CodeSystem = Literal["ICD-10-CM", "ICD-10-PCS"]


# ---------------------------------------------------------------------------
# Internal (strict) models
# ---------------------------------------------------------------------------
class Evidence(BaseModel):
    """The note span that supports a fact, with its offsets once grounded."""
    text: str  # verbatim span from the note
    start: Optional[int] = None  # filled by the validator, not the LLM
    end: Optional[int] = None


class ClinicalFact(BaseModel):
    """One grounded fact (symptom, diagnosis, history item, procedure)."""
    text: str
    status: Status = Status.PRESENT
    evidence: Evidence


class Medication(BaseModel):
    """One grounded medication; grounded on its name."""
    name: str
    dose: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None
    evidence: Evidence


class ICD10Suggestion(BaseModel):
    """A suggested code for one term, or an abstention (code None, needs_review)."""
    source_term: str  # the validated diagnosis/procedure text
    code: Optional[str] = None  # None when confidence insufficient
    description: Optional[str] = None
    code_system: Optional[CodeSystem] = None
    confidence: float = Field(ge=0.0, le=1.0)
    needs_review: bool
    resolution_path: List[str] = Field(default_factory=list)  # audit trail


class RiskIndicator(BaseModel):
    """A risk-lexicon term found in the evidence of a present fact."""
    term: str  # e.g. "severe", "radiating"
    evidence: Evidence


class ExtractionResult(BaseModel):
    """The grounded extraction: every fact here has evidence in the note."""
    chief_complaint: Optional[ClinicalFact] = None
    symptoms: List[ClinicalFact] = Field(default_factory=list)
    diagnosis: List[ClinicalFact] = Field(default_factory=list)
    medical_history: List[ClinicalFact] = Field(default_factory=list)
    medications: List[Medication] = Field(default_factory=list)
    procedures: List[ClinicalFact] = Field(default_factory=list)
    follow_up: Optional[str] = None


class AnsweredBy(BaseModel):
    """One endpoint that answered LLM calls in this run."""
    provider: str  # API host, e.g. integrate.api.nvidia.com
    model: str
    calls: int     # LLM calls of this run it answered (extraction, repair, ICD-10)


class RunMeta(BaseModel):
    """Run metadata for reports: prompt, model, providers, repairs, drops, timing."""
    prompt_version: str
    model: str
    repair_attempts: int = 0
    unsupported_dropped: int = 0
    incoherent_dropped: int = 0  # subset of unsupported: evidence found but did not support the fact
    icd10_tool_calls: int = 0
    latency_ms: int = 0
    summary_mode: Optional[str] = None  # "llm" or "template" (what produced the summary)
    answered_by: List[AnsweredBy] = Field(default_factory=list)  # provider + model per answering endpoint
    fallback_calls: int = 0                # of those calls, answered by the fallback provider
    dropped_facts: List[str] = Field(default_factory=list)  # "field:text(reason)" removed by grounding


# --- Generated summaries (reporting/summary.py) -----------------------------
class SummaryFact(BaseModel):
    """One validated fact as numbered for the summary LLM."""
    id: int
    category: str
    text: str
    status: Status


class SummarySentence(BaseModel):
    """A kept summary sentence and the fact numbers it cites."""
    sentence: str
    facts: List[int] = Field(default_factory=list)  # ids of SummaryFact cited


class DroppedSentence(BaseModel):
    """A summary sentence removed by the checks, with the reason."""
    field: str  # clinician_summary | patient_summary_en | patient_summary_ar
    sentence: str
    # no_citation | bad_citation | uncovered_terms | uncited_fact | number_mismatch
    # | negation_mismatch
    reason: str
    facts: List[int] = Field(default_factory=list)  # the fact numbers the sentence cited


class PatientSummary(BaseModel):
    """Plain-language summary for the patient, in English and Arabic."""
    en: Optional[str] = None
    ar: Optional[str] = None


class SummaryDetail(BaseModel):
    """Citations behind the generated summaries (POST /extract/rich)."""
    mode: Literal["llm", "template"]
    facts: List[SummaryFact] = Field(default_factory=list)
    clinician: List[SummarySentence] = Field(default_factory=list)
    patient_en: List[SummarySentence] = Field(default_factory=list)
    patient_ar: List[SummarySentence] = Field(default_factory=list)
    dropped: List[DroppedSentence] = Field(default_factory=list)
    # why a part fell back, e.g. "llm_error: ..." or "patient_summary_ar: no sentence kept"
    fallbacks: List[str] = Field(default_factory=list)


class MedExtractResponse(ExtractionResult):
    """The full result of POST /extract/rich: facts plus summaries, risk, codes, meta."""
    summary: Optional[str] = None
    patient_summary: Optional[PatientSummary] = None
    summary_detail: Optional[SummaryDetail] = None
    risk_indicators: List[RiskIndicator] = Field(default_factory=list)
    urgency: Optional[Urgency] = None
    icd10_codes: List[ICD10Suggestion] = Field(default_factory=list)
    meta: RunMeta


# ---------------------------------------------------------------------------
# LLM-facing (flat) models: evidence is a plain string. The extractor produces
# this; the validator lifts it into the strict models above.
# ---------------------------------------------------------------------------
class FlatFact(BaseModel):
    """A fact as the LLM writes it: evidence is a plain quoted string."""
    text: str
    status: Status = Status.PRESENT
    evidence: str


class FlatMedication(BaseModel):
    """A medication as the LLM writes it."""
    name: str
    dose: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None
    evidence: str


class FlatCC(BaseModel):
    """The chief complaint as the LLM writes it."""
    text: str
    evidence: str


class LLMExtraction(BaseModel):
    """The LLM's extraction reply, before grounding."""
    chief_complaint: Optional[FlatCC] = None
    symptoms: List[FlatFact] = Field(default_factory=list)
    diagnosis: List[FlatFact] = Field(default_factory=list)
    medical_history: List[FlatFact] = Field(default_factory=list)
    medications: List[FlatMedication] = Field(default_factory=list)
    procedures: List[FlatFact] = Field(default_factory=list)
    follow_up: Optional[str] = None


class ExtractionFailed(Exception):
    """Raised when extraction cannot produce a valid object within the repair budget."""

    def __init__(self, details: List[str]):
        self.details = details
        super().__init__("; ".join(details) if details else "extraction failed")


# ----------------------------------------------------------------------------
# Flat output (to_brief)
# Assignment-conformant output serializer.
#
# The internal pipeline works with the rich models in ``schemas.py`` (facts carry
# ``status`` + ``evidence`` offsets, urgency is routine/elevated/urgent, and a
# ``meta`` block is attached) because evidence grounding is what keeps extraction
# closed-world / non-hallucinated. The *API*, however, must return exactly the
# flat JSON schema defined in the project brief:
#
#     {
#       "chief_complaint": null,          # string
#       "symptoms": [],                   # string[]
#       "diagnosis": [],                  # string[]
#       "medical_history": [],            # string[]
#       "medications": [ {name,dose,frequency,duration} ],
#       "procedures": [],                 # string[]
#       "follow_up": null,                # string
#       "summary": null,                  # string (clinician summary)
#       "patient_summary": null,          # {"en": string, "ar": string}
#       "risk_indicators": [],            # string[]
#       "urgency": null,                  # "low" | "medium" | "high"
#       "icd10_codes": [ ... ]            # bonus: diagnosis -> code (or null)
#     }
#
# This module is the single place that flattens the rich model to that shape.
# Negated and family-history facts are excluded from the affirmative arrays so a
# denied or relative's symptom is never listed as one the patient has (the flat
# schema has no field to mark status). Missing scalar -> null; missing list -> [].
# ----------------------------------------------------------------------------

# Internal documentation-based urgency -> the brief's low/medium/high vocabulary.
_URGENCY_MAP: Dict[str, str] = {
    "routine": "low",
    "elevated": "medium",
    "urgent": "high",
}

# Facts that represent something the patient affirmatively has / had. Negated and
# family-history facts are dropped from the flat lists (no field to express them).
_AFFIRMATIVE = {Status.PRESENT, Status.HISTORICAL, Status.UNCERTAIN}


def _texts(facts: List[ClinicalFact]) -> List[str]:
    """Texts of the affirmative facts (negated and family history left out)."""
    return [f.text for f in facts if f.status in _AFFIRMATIVE]


def to_brief(resp: MedExtractResponse) -> Dict[str, Any]:
    """Flatten a rich ``MedExtractResponse`` to the brief's exact JSON schema."""
    urgency: Optional[str] = _URGENCY_MAP.get(resp.urgency) if resp.urgency else None

    return {
        "chief_complaint": resp.chief_complaint.text if resp.chief_complaint else None,
        "symptoms": _texts(resp.symptoms),
        "diagnosis": _texts(resp.diagnosis),
        "medical_history": _texts(resp.medical_history),
        "medications": [
            {
                "name": m.name,
                "dose": m.dose,
                "frequency": m.frequency,
                "duration": m.duration,
            }
            for m in resp.medications
        ],
        "procedures": _texts(resp.procedures),
        "follow_up": resp.follow_up,
        "summary": resp.summary,
        "patient_summary": (
            {"en": resp.patient_summary.en, "ar": resp.patient_summary.ar}
            if resp.patient_summary else None
        ),
        "risk_indicators": [r.term for r in resp.risk_indicators],
        "urgency": urgency,
        # Bonus (brief §10): map each extracted diagnosis/procedure to a code, or
        # null when the coder could not confidently resolve one.
        "icd10_codes": [
            {
                "diagnosis": c.source_term,
                "code": c.code,
                "description": c.description,
                "confidence": round(c.confidence, 3),
                "needs_review": c.needs_review,
            }
            for c in resp.icd10_codes
        ],
    }
