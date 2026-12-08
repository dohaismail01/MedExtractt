"""reporting.summary
Purpose: generated summaries. The LLM gets only the validated facts (numbered,
         with status), never the note, and writes a clinician summary and a
         patient summary in English and Arabic. Every sentence must cite facts.
         Rules, per sentence (drop reason in brackets):
           1. all: cites at least one fact [no_citation], and only facts that
              exist [bad_citation];
           2. clinician: after removing LINKING_WORDS, 100% of the remaining
              words must appear in the cited facts: their text, their
              verbatim evidence span from the note, or their structured
              fields (dose, frequency, duration) (case-insensitive, simple
              plural/stem match) [uncovered_terms];
           3. clinician + English patient: names no fact it does not cite
              [uncited_fact];
           4. all: every number appears in a cited fact's text or structured
              fields (Arabic-Indic digits normalised) [number_mismatch]. A
              trailing bracketed list of integers that are all cited fact
              numbers, e.g. "(1, 2, 3)", is a citation the model wrote into the
              sentence: it is removed from the sentence first;
           5. all: a cited negated fact needs a negation cue; a negation cue on
              cited facts that are all present is dropped [negation_mismatch].
         Patient summaries are not checked word by word (rule 2): a
         plain-language paraphrase ("high blood pressure" for hypertension)
         cannot be verified by word matching.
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
from typing import Dict, List, Optional, Set, Tuple

from ..config import Settings
from ..llm import JSON_SYSTEM, LLMClient, LLMError
from ..schemas import (DroppedSentence, ExtractionResult, PatientSummary, Status, SummaryDetail,
                       SummaryFact, SummarySentence)
from .report import build_summary

FIELDS = ("clinician_summary", "patient_summary_en", "patient_summary_ar")
_SYSTEM = JSON_SYSTEM
_JSON_OBJ = re.compile(r"\{.*\}", re.S)

# Linking words (rule 2). A clinician sentence may use these around the facts;
# they are removed before the coverage check, and every other word must come
# from the cited facts. Negation words are listed here because rule 5 checks
# them. Numbers are left to rule 4.
LINKING_WORDS = frozenset({
    # from the specification (first list)
    "patient", "patients", "reports", "reported", "presents", "presented",
    "complains", "denies", "denied", "history", "of", "currently", "takes",
    "taking", "was", "were", "has", "had", "with", "and", "no", "not", "on", "for",
    "the", "a", "an", "is", "are", "also", "treated", "started", "given",
    # grammar and structure words
    "in", "at", "to", "by", "from", "as", "or", "but", "be", "been", "have",
    "he", "she", "they", "his", "her", "their", "this", "that", "which", "who",
    "it", "its", "any", "does", "did", "do", "without", "negative", "report",
    "presenting", "complaining", "chief", "complaint", "diagnosis", "diagnosed",
    "noted", "documented", "past", "prior", "known", "plan", "will",
    # field labels: the fact categories of the prompt, and how a sentence names them
    "diagnoses", "medications", "medication", "procedures", "symptoms",
    "include", "includes", "including", "current", "historical",
    # status labels: words that state a status (rule 5 checks negation separately)
    "possible", "possibly", "suspected", "probable", "uncertain", "family",
    # the remaining status labels and procedure verbs. Added after the held-out run
    # (summaries_20261205T153922Z): 12 of its 15 clinician drops were correct
    # sentences lost only to "present", "negated", "performed" or "underwent".
    # Rule 5 still checks negation, so "X is present" about a negated fact fails.
    "present", "negated", "absent", "performed", "underwent", "undergone",
})

# Negation cues (rule 5). English: the specified words plus the "n't"
# contraction. Arabic: the specified words plus their feminine forms
# (ليست, تنفي); a leading conjunction و / ف is ignored.
_NEG_EN = re.compile(r"\b(no|not|denies|denied|without|negative|negated|absent)\b|n't\b", re.I)
_NEG_AR = {"لا", "لم", "ليس", "ليست", "ينفي", "تنفي", "بدون"}
_AR_WORD = re.compile(r"[\u0621-\u064A\u064B-\u0652]+")
_AR_DIACRITICS = re.compile(r"[\u064B-\u0652]")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫", "01234567890123456789.")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_EN_WORD = re.compile(r"[a-z]+|\d+(?:\.\d+)?")
# A bracketed list of integers at the end of a sentence, before or after its final
# punctuation: "... site (1, 2, 3)." / "... site. [4]" (Arabic comma and digits too).
_TRAILING_CITE = re.compile(r"\s*[(\[]\s*(\d+(?:\s*[,،;]\s*\d+)*)\s*[)\]]\s*([.!?؟]?)\s*$")


@lru_cache
def _prompt() -> str:
    """The summary prompt without its HTML comment lines."""
    lines = (Path(__file__).resolve().parent / "summary_prompt.md").read_text(
        encoding="utf-8").splitlines()
    return "\n".join(l for l in lines if not l.lstrip().startswith("<!--")).strip()


# ---- facts --------------------------------------------------------------
def number_facts(result: ExtractionResult) -> Tuple[List[SummaryFact], Dict[int, str], Dict[int, str]]:
    """Number every validated fact. Returns the facts shown to the LLM and, per
    id, (a) the fact's text with its structured fields (dose, frequency,
    duration), which numbers are checked against, and (b) its verbatim evidence
    span from the note, which clinician words may also come from. The LLM is
    shown neither the evidence nor the note."""
    facts: List[SummaryFact] = []
    support: Dict[int, str] = {}
    evidence: Dict[int, str] = {}

    def add(category: str, text: str, status: Status, ev: str = "") -> None:
        """Give the next fact number to one fact and record its support and evidence."""
        i = len(facts) + 1
        facts.append(SummaryFact(id=i, category=category, text=text, status=status))
        support[i] = text
        evidence[i] = ev

    if result.chief_complaint:
        add("chief_complaint", result.chief_complaint.text, result.chief_complaint.status,
            result.chief_complaint.evidence.text)
    for f in result.symptoms:
        add("symptom", f.text, f.status, f.evidence.text)
    for f in result.diagnosis:
        add("diagnosis", f.text, f.status, f.evidence.text)
    for f in result.medical_history:
        add("medical_history", f.text, f.status, f.evidence.text)
    for m in result.medications:
        detail = ", ".join(x for x in (m.dose, m.frequency, m.duration) if x)
        text = f"{m.name} ({detail})" if detail else m.name
        add("medication", text, Status.PRESENT, m.evidence.text)
    for f in result.procedures:
        add("procedure", f.text, f.status, f.evidence.text)
    if result.follow_up:
        add("follow_up", result.follow_up, Status.PRESENT)  # not grounded: no evidence span
    return facts, support, evidence


def _render_facts(facts: List[SummaryFact]) -> str:
    """The numbered fact list as it is shown to the LLM."""
    return "\n".join(f"{f.id}. [{f.category}] {f.text} (status: {f.status.value})"
                     for f in facts)


# ---- parsing --------------------------------------------------------------
def _parse(raw: str) -> Optional[Dict[str, list]]:
    """The three summary lists from the LLM reply, or None if it has no usable JSON.
    A missing or non-list field becomes []."""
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
def _stem(word: str) -> str:
    """Simple plural / suffix stem: pains->pain, fevers->fever, radiating->radiat."""
    for suffix, repl in (("ies", "y"), ("es", ""), ("s", ""), ("ing", ""), ("ed", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + repl
    return word


def _stems(text: str) -> List[str]:
    """Stems of the English words of a text, in order."""
    return [_stem(w) for w in _EN_WORD.findall(text.lower())]


def strip_trailing_citation(sentence: str, cited: List[int]) -> str:
    """Remove a trailing "(1, 2, 3)" / "[4]" when every number in it is one of the
    sentence's cited fact numbers; otherwise return the sentence unchanged."""
    m = _TRAILING_CITE.search(sentence.translate(_DIGITS))
    if not m:
        return sentence
    listed = [int(x) for x in re.split(r"\s*[,،;]\s*", m.group(1))]
    if not all(n in cited for n in listed):
        return sentence
    return sentence[: m.start()].rstrip() + m.group(2)


def numbers(text: str) -> List[str]:
    """Numbers in a text, Arabic-Indic digits normalised to 0-9."""
    return _NUMBER.findall(text.translate(_DIGITS))


def uncovered_terms(sentence: str, cited_text: str) -> List[str]:
    """Rule 2: words of a clinician sentence that are neither linking words,
    numbers, nor found (by stem) in the text of its cited facts."""
    covered: Set[str] = set(_stems(cited_text))
    out: List[str] = []
    for w in _EN_WORD.findall(sentence.lower()):
        if w in LINKING_WORDS or w[0].isdigit():
            continue
        if _stem(w) not in covered:
            out.append(w)
    return out


def _phrase(f: SummaryFact) -> str:
    """The words a sentence must contain to name this fact."""
    # medications are numbered as "name (dose, frequency)"; match on the name
    return f.text.split(" (")[0] if f.category == "medication" else f.text


def _contains(haystack: List[str], needle: List[str]) -> bool:
    """True if ``needle`` occurs as a contiguous run in ``haystack``."""
    n = len(needle)
    return n > 0 and any(haystack[i:i + n] == needle for i in range(len(haystack) - n + 1))


def uncited_facts(sentence: str, cited: List[SummaryFact],
                  facts: List[SummaryFact]) -> List[SummaryFact]:
    """Rule 3: facts the sentence names without citing them. A fact whose text
    is part of a cited fact's text (e.g. the chief complaint repeated as a
    symptom) does not count."""
    sent = _stems(sentence)
    cited_ids = {f.id for f in cited}
    cited_phr = [_stems(_phrase(f)) for f in cited]
    out = []
    for f in facts:
        if f.id in cited_ids:
            continue
        ph = _stems(_phrase(f))
        if any(_contains(c, ph) for c in cited_phr):
            continue
        if _contains(sent, ph):
            out.append(f)
    return out


def has_negation(sentence: str, arabic: bool) -> bool:
    """True if the sentence has a negation cue (English regex, or an Arabic
    negation word, also with a prefixed wa-/fa-, diacritics removed)."""
    if not arabic:
        return bool(_NEG_EN.search(sentence))
    for w in _AR_WORD.findall(sentence):
        w = _AR_DIACRITICS.sub("", w)
        if w in _NEG_AR or (len(w) > 2 and w[0] in "وف" and w[1:] in _NEG_AR):
            return True
    return False


def negation_ok(sentence: str, cited: List[SummaryFact], arabic: bool) -> bool:
    """Rule 5: a cited negated fact needs a cue; facts that are all present may
    not carry one."""
    neg = has_negation(sentence, arabic)
    if any(f.status == Status.NEGATED for f in cited):
        return neg
    if all(f.status == Status.PRESENT for f in cited):
        return not neg
    return True


def check_sentences(items: list, field: str, facts: List[SummaryFact], support: Dict[int, str],
                    evidence: Optional[Dict[int, str]] = None
                    ) -> Tuple[List[SummarySentence], List[DroppedSentence]]:
    """Check each sentence the LLM wrote for one summary field against the facts.

    A sentence is kept only if it cites existing facts and passes the rules:
    clinician words come from the cited facts or their evidence (uncovered_terms),
    it names no uncited fact (uncited_fact, not checked in Arabic), every number
    is in the cited facts (number_mismatch) and negation matches status
    (negation_mismatch). Returns (kept, dropped with the reason)."""
    evidence = evidence or {}
    by_id = {f.id: f for f in facts}
    clinician = field == "clinician_summary"
    arabic = field == "patient_summary_ar"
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
            """Record the current sentence as dropped for ``reason``."""
            dropped.append(DroppedSentence(field=field, sentence=sentence, reason=reason,
                                           facts=ids or []))

        if not ids:
            drop("no_citation")
            continue
        if any(i not in by_id for i in ids):
            drop("bad_citation")
            continue
        cited = [by_id[i] for i in ids]
        sentence = strip_trailing_citation(sentence, ids)
        cited_text = " ".join(support[i] for i in ids)
        if clinician and uncovered_terms(
                sentence, cited_text + " " + " ".join(evidence.get(i, "") for i in ids)):
            drop("uncovered_terms")
            continue
        if not arabic and uncited_facts(sentence, cited, facts):
            drop("uncited_fact")
            continue
        allowed = set(numbers(cited_text))
        if any(n not in allowed for n in numbers(sentence)):
            drop("number_mismatch")
            continue
        if not negation_ok(sentence, cited, arabic):
            drop("negation_mismatch")
            continue
        kept.append(SummarySentence(sentence=sentence, facts=ids))
    return kept, dropped


def _join(sentences: List[SummarySentence]) -> Optional[str]:
    """The kept sentences as one paragraph, or None if there are none."""
    return " ".join(s.sentence for s in sentences) if sentences else None


# ---- entry point --------------------------------------------------------
def _template(result: ExtractionResult, facts: List[SummaryFact],
              fallbacks: List[str]) -> Tuple[Optional[str], Optional[PatientSummary], SummaryDetail]:
    """The deterministic summary (no patient summary), with the reasons it was used."""
    return build_summary(result), None, SummaryDetail(mode="template", facts=facts,
                                                      fallbacks=fallbacks)


def generate_summaries(result: ExtractionResult, client: Optional[LLMClient],
                       cfg: Settings) -> Tuple[Optional[str], Optional[PatientSummary], SummaryDetail]:
    """Clinician summary, patient summary (EN + AR) and the audit detail.

    The LLM sees only the numbered validated facts, never the note. Every
    sentence is checked (check_sentences); the template is used when the mode is
    "template", there are no facts or no client, the call fails, the reply is
    unparseable, or no sentence survives."""
    facts, support, evidence = number_facts(result)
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
    for field, attr in (("clinician_summary", "clinician"),
                        ("patient_summary_en", "patient_en"),
                        ("patient_summary_ar", "patient_ar")):
        kept, dropped = check_sentences(parsed[field], field, facts, support, evidence)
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
