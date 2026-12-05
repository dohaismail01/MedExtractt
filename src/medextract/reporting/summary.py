"""reporting.summary
Purpose: generated summaries. The LLM gets only the validated facts (numbered,
         with status), never the note, and writes a clinician summary and a
         patient summary in English and Arabic. Every sentence must cite facts.
         Checks, per sentence:
           1. citation: cites at least one fact, and only facts that exist;
           2. support (English only): the existing coherence check of the
              sentence against the text of its cited facts;
           3. status (English only): a cited negated / family-history /
              uncertain fact must be worded as absent / a relative's / possible,
              and a sentence citing only affirmative facts may not negate them.
         Arabic sentences get the citation check only.
         A part with no sentence left falls back: the clinician summary to the
         template summary, a patient summary to None. If the LLM call fails or
         nothing is kept anywhere, the whole result is the template summary.
Input:   ExtractionResult (validated facts), an LLM client, Settings
Output:  (summary text, PatientSummary | None, SummaryDetail)
Uses LLM: yes (summary_mode=llm); no (summary_mode=template)
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..config import Settings
from ..grounding import coherence
from ..llm import LLMClient, LLMError
from ..schemas import (DroppedSentence, ExtractionResult, PatientSummary, Status, SummaryDetail,
                       SummaryFact, SummarySentence)
from .report import build_summary

FIELDS = ("clinician_summary", "patient_summary_en", "patient_summary_ar")
_SYSTEM = "You output only valid JSON. No markdown, no commentary."
_JSON_OBJ = re.compile(r"\{.*\}", re.S)

# Words a summary sentence uses around the facts that carry no clinical claim of
# their own. They are removed before the coherence check so "The patient
# reports chest pain" is judged on {chest, pain}. Status cue words are removed
# too: the status check below handles them.
_FILLER = {
    "a", "an", "the", "and", "or", "but", "also", "as", "of", "in", "on", "at", "for",
    "to", "by", "from", "with", "this", "that", "these", "those", "which", "who",
    "it", "its", "is", "are", "was", "were", "be", "been", "being", "has", "have",
    "had", "having", "do", "does", "did", "will", "would", "can", "there", "here",
    "he", "she", "they", "him", "her", "his", "them", "their", "you", "your", "we",
    "our", "patient", "patients", "person", "man", "woman", "male", "female",
    "presents", "presented", "presenting", "present", "reports", "reported", "report",
    "reporting", "complains", "complained", "complaint", "complaints", "chief", "main",
    "noted", "notes", "note", "documented", "describes", "described", "mentions",
    "says", "said", "told", "states", "stated", "shows", "showed", "found", "including",
    "includes", "include", "such", "other", "currently", "current", "now", "today",
    "symptom", "symptoms", "sign", "signs", "condition", "conditions", "problem",
    "problems", "diagnosis", "diagnoses", "diagnosed", "medication", "medications",
    "medicine", "medicines", "drug", "drugs", "taking", "takes", "take", "taken",
    "started", "starting", "prescribed", "given", "receives", "receiving", "received",
    "procedure", "procedures", "performed", "underwent", "undergo", "done", "had",
    "plan", "planned", "follow", "followup", "up", "history", "past", "previous",
    "previously", "prior", "before", "known", "experiences", "experiencing",
    "experienced", "feel", "feels", "feeling", "felt", "visit", "doctor", "doctors",
    "team", "care", "includes",
    # status cues (checked separately)
    "no", "not", "denies", "denied", "deny", "denying", "without", "absent",
    "negative", "none", "never", "ruled", "out", "free", "don", "doesn", "didn",
    "isn", "wasn", "family", "relative", "relatives", "mother", "father", "brother",
    "sister", "sibling", "siblings", "parent", "parents", "grandmother", "grandfather",
    "aunt", "uncle", "son", "daughter", "maternal", "paternal", "possible", "possibly",
    "may", "might", "could", "suspected", "suspect", "likely", "probable", "probably",
    "uncertain", "unclear", "questionable", "considered", "consider",
}

_NEGATION = re.compile(
    r"\b(no|not|denies|denied|deny|denying|without|absent|negative|none|never|"
    r"ruled out|free of)\b|n't\b", re.I)
_FAMILY = re.compile(
    r"\b(family|relatives?|mother|father|brother|sister|siblings?|parents?|"
    r"grandmother|grandfather|grandparents?|aunt|uncle|son|daughter|maternal|"
    r"paternal|cousin)\b", re.I)
_UNCERTAIN = re.compile(
    r"\b(possible|possibly|may|might|could|suspected|suspect|likely|probable|"
    r"probably|uncertain|unclear|questionable|query|considered|consider|"
    r"cannot be excluded|rule out)\b", re.I)


@lru_cache
def _prompt() -> str:
    lines = (Path(__file__).resolve().parent / "summary_prompt.md").read_text(
        encoding="utf-8").splitlines()
    return "\n".join(l for l in lines if not l.lstrip().startswith("<!--")).strip()


# ---- facts --------------------------------------------------------------
def number_facts(result: ExtractionResult) -> Tuple[List[SummaryFact], Dict[int, str]]:
    """Number every validated fact. Returns the facts shown to the LLM and, per
    id, the text a sentence citing that fact is checked against."""
    facts: List[SummaryFact] = []
    support: Dict[int, str] = {}

    def add(category: str, text: str, status: Status, extra: str = "") -> None:
        i = len(facts) + 1
        facts.append(SummaryFact(id=i, category=category, text=text, status=status))
        support[i] = f"{text} {extra}".strip()

    if result.chief_complaint:
        add("chief_complaint", result.chief_complaint.text, result.chief_complaint.status)
    for f in result.symptoms:
        add("symptom", f.text, f.status)
    for f in result.diagnosis:
        add("diagnosis", f.text, f.status)
    for f in result.medical_history:
        add("medical_history", f.text, f.status)
    for m in result.medications:
        detail = ", ".join(x for x in (m.dose, m.frequency, m.duration) if x)
        text = f"{m.name} ({detail})" if detail else m.name
        add("medication", text, Status.PRESENT)
    for f in result.procedures:
        add("procedure", f.text, f.status)
    if result.follow_up:
        add("follow_up", result.follow_up, Status.PRESENT)
    return facts, support


def _render_facts(facts: List[SummaryFact]) -> str:
    return "\n".join(f"{f.id}. [{f.category}] {f.text} (status: {f.status.value})"
                     for f in facts)


# ---- parsing --------------------------------------------------------------
def _parse(raw: str) -> Optional[Dict[str, list]]:
    m = _JSON_OBJ.search(raw or "")
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not any(k in data for k in FIELDS):
        return None
    return {k: data.get(k) if isinstance(data.get(k), list) else [] for k in FIELDS}


def _ids(raw_ids) -> Optional[List[int]]:
    """Citation list -> ints; None if any entry is not an integer."""
    if not isinstance(raw_ids, list):
        return None
    out: List[int] = []
    for x in raw_ids:
        if isinstance(x, bool):
            return None
        if isinstance(x, float) and x.is_integer():
            x = int(x)
        if not isinstance(x, int):
            try:
                x = int(str(x).strip().strip("[]"))
            except ValueError:
                return None
        if x not in out:
            out.append(x)
    return out


# ---- checks ---------------------------------------------------------------
def sentence_support(sentence: str, cited_text: str, token_fuzz: int = 85) -> float:
    """Coherence of a sentence against the text of its cited facts, after
    removing summary filler and status cue words."""
    words = re.findall(r"[A-Za-z0-9]+", sentence)
    content = " ".join(w for w in words if w.lower() not in _FILLER)
    if not content.strip():
        return 0.0  # nothing clinical in the sentence: nothing to support it
    return coherence(content, cited_text, token_fuzz)


def status_ok(sentence: str, cited: List[SummaryFact]) -> bool:
    """A negated / family-history / uncertain fact must keep its status in the
    wording; a sentence citing only affirmative facts may not negate them."""
    statuses = {f.status for f in cited}
    if Status.NEGATED in statuses and not _NEGATION.search(sentence):
        return False
    if Status.FAMILY_HISTORY in statuses and not _FAMILY.search(sentence):
        return False
    if Status.UNCERTAIN in statuses and not _UNCERTAIN.search(sentence):
        return False
    if Status.NEGATED not in statuses and _NEGATION.search(sentence):
        return False
    return True


def check_sentences(items: list, field: str, facts: List[SummaryFact],
                    support: Dict[int, str], cfg: Settings,
                    english: bool) -> Tuple[List[SummarySentence], List[DroppedSentence]]:
    by_id = {f.id: f for f in facts}
    kept: List[SummarySentence] = []
    dropped: List[DroppedSentence] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        sentence = " ".join(str(item.get("sentence") or "").split())
        if not sentence:
            continue
        ids = _ids(item.get("facts"))

        def drop(reason: str) -> None:
            dropped.append(DroppedSentence(field=field, sentence=sentence, reason=reason))

        if not ids:
            drop("no_citation")
            continue
        if any(i not in by_id for i in ids):
            drop("unknown_fact")
            continue
        cited = [by_id[i] for i in ids]
        if english:
            cited_text = " ".join(support[i] for i in ids)
            if sentence_support(sentence, cited_text, cfg.coherence_token_fuzz) < cfg.coherence_min_coverage:
                drop("unsupported")
                continue
            if not status_ok(sentence, cited):
                drop("status_mismatch")
                continue
        kept.append(SummarySentence(sentence=sentence, facts=ids))
    return kept, dropped


def _join(sentences: List[SummarySentence]) -> Optional[str]:
    return " ".join(s.sentence for s in sentences) if sentences else None


# ---- entry point --------------------------------------------------------
def _template(result: ExtractionResult, facts: List[SummaryFact],
              fallbacks: List[str]) -> Tuple[Optional[str], Optional[PatientSummary], SummaryDetail]:
    return build_summary(result), None, SummaryDetail(mode="template", facts=facts,
                                                      fallbacks=fallbacks)


def generate_summaries(result: ExtractionResult, client: Optional[LLMClient],
                       cfg: Settings) -> Tuple[Optional[str], Optional[PatientSummary], SummaryDetail]:
    facts, support = number_facts(result)
    if cfg.summary_mode == "template":
        return _template(result, facts, [])
    if not facts:
        return _template(result, facts, ["no_facts"])
    if client is None:
        return _template(result, facts, ["no_llm_client"])

    prompt = _prompt().replace("{facts}", _render_facts(facts))
    try:
        raw = client.complete(_SYSTEM, prompt)
    except LLMError as e:
        return _template(result, facts, [f"llm_error: {' '.join(str(e).split())[:120]}"])

    parsed = _parse(raw)
    if parsed is None:
        return _template(result, facts, ["unparseable"])

    detail = SummaryDetail(mode="llm", facts=facts)
    for field, attr, english in (("clinician_summary", "clinician", True),
                                 ("patient_summary_en", "patient_en", True),
                                 ("patient_summary_ar", "patient_ar", False)):
        kept, dropped = check_sentences(parsed[field], field, facts, support, cfg, english)
        setattr(detail, attr, kept)
        detail.dropped.extend(dropped)
        if not kept:
            detail.fallbacks.append(f"{field}: no sentence kept")

    if not (detail.clinician or detail.patient_en or detail.patient_ar):
        tmpl = _template(result, facts, detail.fallbacks)
        tmpl[2].dropped = detail.dropped
        return tmpl

    # the clinician summary falls back to the template; a patient summary has no
    # template equivalent and is left empty
    summary = _join(detail.clinician) or build_summary(result)
    en, ar = _join(detail.patient_en), _join(detail.patient_ar)
    patient = PatientSummary(en=en, ar=ar) if (en or ar) else None
    return summary, patient, detail
