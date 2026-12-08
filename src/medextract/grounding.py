"""grounding
Purpose: parse the model's JSON into the schema, then keep only facts backed by the note.
         1. Structure: JSON -> LLMExtraction; failure raises StructuralError (-> repair).
         2. Location: the evidence span must be in the note (exact, then fuzzy).
         3. Coherence: the evidence must mention the fact's content words
            ("Patient reports cough." does not support "pneumonia").
         Evidence "<cue> <item>" is also accepted when the note lists the item under
         one cue ("denies chest pain, shortness of breath" -> "denies shortness of
         breath"): the item must be verbatim and the cue earlier in the same
         sentence with no scope break ("but", "reports", ...) in between.
         Word-based: it cannot prove medical truth and drops true synonyms ("afib").
Input:   the note and the model's raw output
Output:  GroundingReport (validated facts + counts of dropped facts)
Uses LLM: no
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from pydantic import ValidationError
from rapidfuzz import fuzz

from .schemas import ClinicalFact, Evidence, ExtractionResult, FlatFact, LLMExtraction, Medication, Status

_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
_FIRST_OBJ = re.compile(r"\{.*\}", re.S)


class StructuralError(ValueError):
    """The model reply is not valid JSON for the schema; ``details`` lists the errors."""
    def __init__(self, details: List[str]):
        self.details = details
        super().__init__("; ".join(details))


@dataclass
class GroundingReport:
    """The grounded result plus counts of what grounding dropped or fuzzy-matched."""
    result: ExtractionResult
    unsupported_dropped: int = 0  # total facts dropped (both reasons below)
    incoherent_dropped: int = 0   # subset: evidence found but did not support the fact
    fuzzy_matches: int = 0
    dropped_terms: List[str] = field(default_factory=list)


# --- Layer A ---------------------------------------------------------------
def _find_json(text: str) -> str:
    """The JSON object in a model reply (inside a code fence, or the first {...})."""
    m = _JSON_FENCE.search(text) or _FIRST_OBJ.search(text)
    if not m:
        raise StructuralError(["no JSON object found in model output"])
    return m.group(1) if m.re is _JSON_FENCE else m.group(0)


def parse_structural(raw: str) -> LLMExtraction:
    """Parse and schema-check a model reply; raises StructuralError with readable details."""
    try:
        data = json.loads(_find_json(raw))
    except json.JSONDecodeError as e:
        raise StructuralError([f"json: {e}"]) from e
    try:
        return LLMExtraction.model_validate(data)
    except ValidationError as e:
        details = [f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
                   for err in e.errors()]
        raise StructuralError(details) from e


# --- Layer B ---------------------------------------------------------------
def _norm(s: str) -> str:
    """Lower-case and collapse whitespace, for matching evidence against the note."""
    return re.sub(r"\s+", " ", s.lower()).strip()


# Function words that carry no clinical content; ignored when measuring whether
# the evidence supports the fact so that "shortness of breath" is judged on
# {shortness, breath}, not on "of".
_COHERENCE_STOP = {
    "a", "an", "the", "of", "to", "for", "with", "without", "and", "or", "in",
    "on", "at", "is", "are", "was", "were", "has", "have", "had", "his", "her",
    "their", "patient", "reports", "report", "reported", "reports", "complains",
    "complaining", "presents", "presenting", "denies", "denied", "history",
    "status", "post", "left", "right", "no", "not", "any", "he", "she", "they",
}


def _content_tokens(s: str) -> List[str]:
    """Content words of a phrase (lowercased, punctuation stripped, function
    words and 1-char tokens removed)."""
    toks = re.findall(r"[a-z0-9]+", s.lower())
    return [t for t in toks if len(t) > 1 and t not in _COHERENCE_STOP]


def _token_supported(token: str, ev_tokens: List[str], token_fuzz: int) -> bool:
    """True if a fact token is present in the evidence tokens: exact, shared
    stem/prefix (radiating~radiate), or a high fuzzy ratio (typo tolerance)."""
    for et in ev_tokens:
        if token == et:
            return True
        # shared 4+ char prefix handles simple morphology (radiating/radiation)
        if len(token) >= 5 and len(et) >= 5 and token[:5] == et[:5]:
            return True
        if fuzz.ratio(token, et) >= token_fuzz:
            return True
    return False


def coherence(fact_text: str, evidence: str, token_fuzz: int = 85) -> float:
    """Fraction of the fact's content tokens that are supported by the evidence.

    1.0 means the evidence mentions everything the fact claims; 0.0 means it
    mentions none of it (e.g. fact "pneumonia" vs evidence "Patient reports
    cough."). A fact with no content tokens of its own falls back to a
    whole-phrase fuzzy containment check against the evidence.
    """
    ft = _content_tokens(fact_text)
    ev_all = re.findall(r"[a-z0-9]+", evidence.lower())
    if not ft:
        # e.g. text is only function words / a single short token: require the
        # normalized text to appear (fuzzily) inside the evidence.
        return 1.0 if fuzz.partial_ratio(_norm(fact_text), _norm(evidence)) >= 90 else 0.0
    hits = sum(1 for t in ft if _token_supported(t, ev_all, token_fuzz))
    return hits / len(ft)


def locate(note: str, span: str) -> Optional[Tuple[int, int]]:
    """Find span in note (case-insensitive, whitespace-flexible). Offsets are in
    the ORIGINAL note index space, or None if not found exactly."""
    if not span:
        return None
    pattern = re.escape(span.strip())
    pattern = re.sub(r"\\?\s+", r"\\s+", pattern)  # flexible whitespace
    m = re.search(pattern, note, re.I)
    return (m.start(), m.end()) if m else None


# Leading assertion cues the model tends to prepend to each item of a list
# ("Patient denies chest pain, shortness of breath, and dizziness" ->
# evidence "denies shortness of breath"). Longest first.
_CUES = [
    "negative for", "family history of", "history of", "denies any", "denies",
    "denied", "no evidence of", "no", "without", "h/o", "status post", "s/p",
    "possible", "probable", "likely", "suspected", "r/o", "rule out",
    "mother has", "father has", "mother had", "father had",
]
_CUE_RE = re.compile(r"^\s*(" + "|".join(re.escape(c) for c in _CUES) + r")\b[\s:]*", re.I)
_SENT_END = re.compile(r"[.!?;\n]")
# "denies ... dizziness" / "denies … dizziness": the model marks skipped list items.
_LEADING_ELLIPSIS = re.compile(r"^(?:\.{2,}|…)\s*")
# Words that end a cue's scope inside a sentence ("denies chest pain but reports
# dizziness"): if one sits between the cue and the item, the cue does not apply.
_SCOPE_BREAK = re.compile(
    r"\b(but|however|although|though|except|yet|whereas|while|reports?|reported|complains?|"
    r"has|have|had|presents?|presented|endorses?|admits?|positive|now|currently|which|who)\b",
    re.I)


def locate_split_cue(note: str, span: str) -> Optional[Tuple[int, int]]:
    """Evidence written as "<cue> <item>" where the note has "<cue> A, B and <item>".
    Accepted only if <item> is verbatim in the note and <cue> occurs before it in
    the SAME sentence. An ellipsis the model put for the skipped items ("denies ...
    dizziness") is allowed; the same checks apply. Returns offsets from the cue to
    the end of the item (a real note substring), or None."""
    m = _CUE_RE.match(span or "")
    if not m:
        return None
    cue, rest = m.group(1), _LEADING_ELLIPSIS.sub("", span[m.end():].strip())
    if not rest:
        return None
    rest_pat = re.sub(r"\\?\s+", r"\\s+", re.escape(rest))
    cue_pat = re.sub(r"\\?\s+", r"\\s+", re.escape(cue))
    for item in re.finditer(rf"(?<![a-z0-9]){rest_pat}(?![a-z0-9])", note, re.I):
        sent_start = max((e.end() for e in _SENT_END.finditer(note, 0, item.start())), default=0)
        cues = list(re.finditer(rf"\b{cue_pat}\b", note[sent_start:item.start()], re.I))
        if not cues:
            continue
        cue_start = sent_start + cues[-1].start()
        between = note[sent_start + cues[-1].end():item.start()]
        if _SCOPE_BREAK.search(between):
            continue
        return cue_start, item.end()
    return None


def _ground_span(note: str, note_norm: str, span: str, fuzzy_threshold: int):
    """Return (Evidence | None, is_fuzzy)."""
    loc = locate(note, span) or locate_split_cue(note, span)
    if loc:
        # store the verbatim note substring, not the LLM's
        # span, which may differ in case/whitespace after flexible matching.
        return Evidence(text=note[loc[0]:loc[1]], start=loc[0], end=loc[1]), False
    # fuzzy fallback: accepted but no reliable offsets. If the span starts with
    # an assertion cue ("no", "denies", "history of"), the matched part of the
    # note must contain that cue too: "no dizziness" must not match "and dizziness".
    if span:
        span_norm = _norm(span)
        al = fuzz.partial_ratio_alignment(span_norm, note_norm)
        if al is not None and al.score >= fuzzy_threshold:
            cue = _CUE_RE.match(span_norm)
            window = note_norm[al.dest_start:al.dest_end]
            if cue is None or re.search(rf"\b{re.escape(cue.group(1).lower())}\b", window):
                return Evidence(text=span, start=None, end=None), True
    return None, False


def ground(
    note: str,
    flat: LLMExtraction,
    fuzzy_threshold: int = 90,
    min_coverage: float = 0.5,
    token_fuzz: int = 85,
) -> GroundingReport:
    """Keep only facts whose evidence is found in the note (exact, list-cue or fuzzy)
    and actually supports the fact (coherence). Everything else is dropped and counted."""
    note_norm = _norm(note)
    rep = GroundingReport(result=ExtractionResult(follow_up=flat.follow_up))

    def accept(fact_text: str, evidence: str, label: str):
        """Location (step 1) + coherence (step 2). Returns Evidence or None,
        recording the drop reason. ``evidence`` is the LLM-supplied span; the
        stored Evidence uses the verbatim note substring where located."""
        ev, fuzzy = _ground_span(note, note_norm, evidence, fuzzy_threshold)
        if ev is None:
            rep.unsupported_dropped += 1
            rep.dropped_terms.append(f"{label}:{fact_text}(evidence_not_found)")
            return None
        # step 2: does the (located) evidence actually support the fact?
        if coherence(fact_text, ev.text, token_fuzz) < min_coverage:
            rep.unsupported_dropped += 1
            rep.incoherent_dropped += 1
            rep.dropped_terms.append(f"{label}:{fact_text}(incoherent)")
            return None
        if fuzzy:
            rep.fuzzy_matches += 1
        return ev

    def ground_facts(items: List[FlatFact], label: str) -> List[ClinicalFact]:
        """Ground one list of facts; keeps status and the located evidence."""
        out: List[ClinicalFact] = []
        for f in items:
            ev = accept(f.text, f.evidence, label)
            if ev is not None:
                out.append(ClinicalFact(text=f.text, status=f.status, evidence=ev))
        return out

    # chief complaint
    if flat.chief_complaint:
        ev = accept(flat.chief_complaint.text, flat.chief_complaint.evidence, "chief_complaint")
        if ev is not None:
            rep.result.chief_complaint = ClinicalFact(
                text=flat.chief_complaint.text, status=Status.PRESENT, evidence=ev
            )

    rep.result.symptoms = ground_facts(flat.symptoms, "symptom")
    rep.result.diagnosis = ground_facts(flat.diagnosis, "diagnosis")
    rep.result.medical_history = ground_facts(flat.medical_history, "history")
    rep.result.procedures = ground_facts(flat.procedures, "procedure")

    meds: List[Medication] = []
    for m in flat.medications:
        # medications are grounded on the drug NAME (the fact being asserted).
        ev = accept(m.name, m.evidence, "medication")
        if ev is not None:
            meds.append(Medication(name=m.name, dose=m.dose, frequency=m.frequency,
                                   duration=m.duration, evidence=ev))
    rep.result.medications = meds
    return rep
