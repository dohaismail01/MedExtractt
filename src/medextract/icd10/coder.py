"""icd10.coder
Purpose: suggest one ICD-10-CM code per validated diagnosis, or abstain.
         rag (default): retrieve the top-k NLM candidates, the LLM picks one by
           index (or none), the pick is re-validated. It cannot write a new code.
           If the pick is none / below min_conf (or nothing was retrieved) and
           MEDEXTRACT_ICD10_REWRITE is on, the LLM proposes up to 3 search
           phrases with the same meaning, retrieval runs again on them, the
           candidates are merged and the selection runs once more.
         deterministic: take the best lexical NLM match (no LLM); also the
           fallback when the selection call fails.
         Negated and family-history facts are never coded. Every step is
         recorded in resolution_path; tool calls are capped per term and note.
Input:   ExtractionResult (validated facts)
Output:  list of ICD10Suggestion and the number of tool calls
Uses LLM: yes in rag mode; no in deterministic mode
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

from ..config import Settings
from ..llm import JSON_SYSTEM, LLMClient, LLMError
from ..schemas import ClinicalFact, ExtractionResult, ICD10Suggestion, Status
from .source import Candidate, Icd10Source, Icd10Tools, get_source

# Statuses worth coding. Negated / family_history are excluded: coding a denied
# condition or a relative's condition would misrepresent the patient's record.
_CODEABLE = {Status.PRESENT, Status.HISTORICAL, Status.UNCERTAIN}

_QUALIFIERS = re.compile(
    r"\b(acute|chronic|severe|mild|moderate|possible|likely|suspected|bilateral|"
    r"left|right|upper|lower|unspecified)\b",
    re.I,
)


# NLM results requested per retrieval query before re-ranking to top-k. NLM
# returns matches in its own order, so a small pool can miss the common code
# (e.g. "hypertension" -> I10 is not in the first 7 hits).
_RAG_POOL = 20
_SELECT_SYSTEM = JSON_SYSTEM
_JSON_OBJ = re.compile(r"\{.*\}", re.S)
# Query rewriting: at most this many phrases, each at most this long. A phrase
# shaped like an ICD-10 code is discarded so the model cannot steer retrieval
# to a code it made up.
_REWRITE_MAX = 3
_REWRITE_MAX_CHARS = 100
_CODE_LIKE = re.compile(r"^[A-Z][0-9][0-9A-Z](\.?[0-9A-Z]{1,4})?$", re.I)

# Generic-code probe. NLM ranks by lexical match, so the plain "unspecified" code
# is often missing from the top-k (eval: J18.9, I50.9, I82.409, K29.70). One extra
# query "<term> unspecified" adds the single most generic hit as candidate k+1;
# the LLM still decides (selection rule 3 prefers it when the note gives no detail).
_GENERIC_MARK = re.compile(r"\bunspecified\b|\bnot elsewhere classified\b", re.I)
_GENERIC_FILLER = {
    "unspecified", "organism", "site", "type", "not", "elsewhere", "classified",
    "of", "and", "or", "the", "a", "an", "in", "to", "with", "due",
}
_WITHOUT_CLAUSE = re.compile(r"\bwithout\b[^,;]*", re.I)


def _words(text: str) -> List[str]:
    """Lower-case alphanumeric words of a text."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _covers(term_word: str, desc_words: List[str]) -> bool:
    """True if a code description contains the term word (or a word with its first 4 letters)."""
    return any(w == term_word or (len(term_word) >= 4 and w.startswith(term_word[:4]))
               for w in desc_words)


def generic_rank(term: str, description: str) -> Optional[Tuple[int, int, int]]:
    """Sort key for the generic-code probe (lower = more generic), or None if the
    description is not a generic code for ``term``: it must say "unspecified" (or
    "not elsewhere classified") and contain every content word of the term.
    Key: (words beyond the term, -count of "unspecified", length). A "without ..."
    clause is not counted (K29.70 "..., without bleeding" beats K29.71 "with bleeding")."""
    if not _GENERIC_MARK.search(description):
        return None
    term_words = [w for w in _words(term) if w not in _GENERIC_FILLER]
    desc_words = _words(description)
    if not term_words or not all(_covers(t, desc_words) for t in term_words):
        return None
    extra = [w for w in _words(_WITHOUT_CLAUSE.sub("", description))
             if w not in _GENERIC_FILLER and not any(_covers(t, [w]) for t in term_words)]
    return (len(extra), -len(re.findall(r"\bunspecified\b", description, re.I)),
            len(desc_words))


def _load_prompt(name: str) -> str:
    """Read a prompt file next to this module, without its HTML comment lines."""
    # drop the leading HTML version comment; it is for humans, not the model
    lines = (Path(__file__).resolve().parent / name).read_text(encoding="utf-8").splitlines()
    return "\n".join(l for l in lines if not l.lstrip().startswith("<!--")).strip()


@lru_cache
def _select_prompt() -> str:
    """The prompt the LLM uses to pick one candidate code (read once)."""
    return _load_prompt("select_prompt.md")


@lru_cache
def _rewrite_prompt() -> str:
    """The prompt the LLM uses to propose new search phrases (read once)."""
    return _load_prompt("rewrite_prompt.md")


def _short(text: object, n: int = 160) -> str:
    """One-line text cut to n characters, for the audit trail."""
    out = " ".join(str(text).split())
    return out if len(out) <= n else out[: n - 3] + "..."


class Icd10Coder:
    """Suggests one ICD-10 code per codeable fact, or abstains.

    RAG mode: NLM retrieval -> LLM picks a candidate -> the code is re-validated.
    Deterministic mode: string match on the NLM results, no LLM.
    Every suggestion keeps its resolution_path (the audit trail)."""
    def __init__(self, source: Optional[Icd10Source] = None, cfg: Optional[Settings] = None,
                 client: Optional[LLMClient] = None):
        """``source`` defaults to the NLM API, ``cfg`` to the shared settings;
        without a ``client`` the coder runs in deterministic mode."""
        from ..config import settings as default
        self.cfg = cfg or default
        self.source = source or get_source()
        # The LLM used for RAG selection. Without one, RAG mode falls back to
        # the deterministic path.
        self.client = client

    @property
    def mode(self) -> str:
        """Return "rag" when configured and an LLM client exists, else "deterministic"."""
        if self.cfg.icd10_mode == "rag" and self.client is not None:
            return "rag"
        return "deterministic"

    def _abstain(self, term: str, path: List[str], conf: float = 0.0,
                 code_system: Optional[str] = None) -> ICD10Suggestion:
        """No code: record the abstention in the path and flag the term for review."""
        path.append("abstain")
        return ICD10Suggestion(source_term=term, code=None, confidence=conf,
                               needs_review=True, code_system=code_system,
                               resolution_path=path)

    def resolve(self, term: str, tools: Icd10Tools, code_type: str = "CM",
                evidence: Optional[str] = None, status: str = "present",
                context: Optional[List[str]] = None) -> ICD10Suggestion:
        """Code one term with the active mode (see ``mode``)."""
        if self.mode == "rag":
            return self.resolve_rag(term, tools, code_type=code_type,
                                    evidence=evidence, status=status, context=context)
        return self.resolve_deterministic(term, tools, code_type=code_type)

    # ------------------------------------------------------------------ RAG
    def resolve_rag(self, term: str, tools: Icd10Tools, code_type: str = "CM",
                    evidence: Optional[str] = None, status: str = "present",
                    context: Optional[List[str]] = None) -> ICD10Suggestion:
        """Retrieve top-k candidates -> LLM selects one (or none) -> validate.

        ``context`` lists the other codeable conditions from the same note; the
        prompt uses it to prefer a combination code that names one of them."""
        cfg = self.cfg
        path: List[str] = ["mode:rag"]
        code_system = "ICD-10-CM" if code_type == "CM" else "ICD-10-PCS"

        if code_type == "PCS" and not tools.supports_pcs:
            path.append("pcs_unsupported")
            return self._abstain(term, path, code_system=None)

        term_calls = 0

        def can_call() -> bool:
            """True while both the per-term and the per-note tool-call budgets allow a call."""
            return (term_calls < cfg.max_icd10_tool_calls_per_term
                    and tools.calls < cfg.max_icd10_tool_calls_per_note)

        def retrieve(q: str) -> List[Candidate]:
            """One NLM search for ``q``, counted against the budgets."""
            nonlocal term_calls
            if not can_call():
                path.append("budget_exhausted")
                return []
            term_calls += 1
            # Ask NLM for a wider pool, then keep the top-k by lexical score.
            res = list(tools.search_codes(q, code_type=code_type,
                                          limit=max(_RAG_POOL, cfg.icd10_top_k)))
            res = res[: cfg.icd10_top_k]
            path.append(f"retrieve:{q}:{len(res)}")
            return res

        # 1) Retrieve. The exact term first; if it yields fewer than k candidates,
        # merge in broader queries (modifiers dropped, "with ..." clause dropped)
        # so the LLM sees the close alternatives. Head noun only as a last resort.
        cands: List[Candidate] = []
        seen_codes = set()

        def add(found: List[Candidate]) -> None:
            """Add new candidates (no duplicate codes) up to top_k."""
            for c in found:
                if c.code.upper() not in seen_codes and len(cands) < cfg.icd10_top_k:
                    seen_codes.add(c.code.upper())
                    cands.append(c)

        queries = [term]
        broadened = re.sub(r"\s+", " ", _QUALIFIERS.sub("", term)).strip()
        core = re.split(r"\b(?:with|without|due to)\b|[,;(]", broadened or term, maxsplit=1)[0].strip()
        for q in (broadened, core):
            if q and q.lower() not in {x.lower() for x in queries}:
                queries.append(q)
        for i, q in enumerate(queries):
            if len(cands) >= cfg.icd10_top_k or (i > 0 and not can_call()):
                break
            if i > 0:
                path.append("broaden:" + ("drop_modifier" if q == broadened else "core_term"))
            add(retrieve(q))
        if not cands:
            head = term.split()[-1] if term.split() else term
            if head.lower() not in {x.lower() for x in queries} and can_call():
                path.append("broaden:head_noun")
                add(retrieve(head))
        # 1b) Generic-code probe: one extra query, at most one extra candidate.
        # Skipped when the term already says "unspecified", when nothing was
        # retrieved (rewriting handles that) or when a call must stay in reserve.
        if (cfg.icd10_generic_probe and cands and code_type == "CM"
                and not _GENERIC_MARK.search(term)
                and term_calls + 1 < cfg.max_icd10_tool_calls_per_term
                and tools.calls + 1 < cfg.max_icd10_tool_calls_per_note):
            ranked = sorted(
                ((generic_rank(term, c.description), c) for c in retrieve(f"{term} unspecified")),
                key=lambda rc: rc[0] if rc[0] is not None else (999, 0, 999))
            best = next((c for r, c in ranked if r is not None), None)
            if best is None:
                path.append("generic_probe:none")
            elif best.code.upper() in seen_codes:
                path.append(f"generic_probe:already:{best.code}")
            else:
                seen_codes.add(best.code.upper())
                cands.append(best)
                path.append(f"generic_probe:added:{best.code}")
        # 2) Augment + generate: the LLM picks from the numbered list only.
        # 3) Validate the selection (see _select).
        outcome = ("empty", None, None)
        if cands:
            self._log_candidates(path, cands)
            outcome = self._select(term, cands, status, evidence, context, path)
        if outcome[0] == "llm_error":
            # LLM unavailable -> keep the original deterministic path as fallback.
            path.append("fallback:deterministic")
            det = self.resolve_deterministic(term, tools, code_type=code_type)
            det.resolution_path = path + det.resolution_path
            return det

        # 4) Query rewriting: one round when nothing was found, the model chose
        # none, or its pick is below min_conf. The LLM only proposes search
        # phrases; codes still come from retrieval and selection by index.
        if outcome[0] in ("empty", "none", "low") and cfg.icd10_rewrite:
            low_conf = outcome[2] if outcome[0] == "low" else None
            phrases = self._rewrite(term, status, evidence, queries, path)
            before = len(cands)
            for q in phrases:
                # keep one call in reserve to validate a pick
                if not (term_calls + 1 < cfg.max_icd10_tool_calls_per_term
                        and tools.calls + 1 < cfg.max_icd10_tool_calls_per_note):
                    path.append("budget_exhausted")
                    break
                for c in retrieve(q):
                    if c.code.upper() not in seen_codes and len(cands) < before + cfg.icd10_top_k:
                        seen_codes.add(c.code.upper())
                        cands.append(c)
            path.append(f"rewrite:new_candidates:{len(cands) - before}")
            if len(cands) > before:
                self._log_candidates(path, cands)
                outcome = self._select(term, cands, status, evidence, context, path)
                if outcome[0] == "llm_error":
                    return self._abstain(term, path, code_system=code_system)
            elif low_conf is not None:
                outcome = ("low", None, low_conf)

        kind, chosen, conf = outcome
        if kind in ("empty", "invalid"):
            return self._abstain(term, path, code_system=code_system)
        if kind == "none":
            return self._abstain(term, path, conf=0.0, code_system=code_system)
        if kind == "low":
            return self._abstain(term, path, conf=conf or 0.0, code_system=code_system)

        if not can_call():
            path.append("budget_exhausted")
            return self._abstain(term, path, conf=conf, code_system=code_system)
        term_calls += 1
        valid = tools.validate_code(chosen.code)
        path.append(f"validate:{chosen.code}:{'ok' if valid else 'invalid'}")
        if not valid:
            return self._abstain(term, path, conf=conf, code_system=code_system)

        needs_review = conf < cfg.icd10_accept_threshold
        path.append("accept:needs_review" if needs_review else "accept")
        return ICD10Suggestion(
            source_term=term, code=chosen.code, description=chosen.description,
            code_system=code_system, confidence=conf, needs_review=needs_review,
            resolution_path=path,
        )

    @staticmethod
    def _log_candidates(path: List[str], cands: List[Candidate]) -> None:
        """Record the numbered candidate list in the audit trail."""
        path.append("candidates:" + " | ".join(
            f"{i}={c.code} {_short(c.description, 80)}" for i, c in enumerate(cands, 1)))

    def _select(self, term: str, cands: List[Candidate], status: str,
                evidence: Optional[str], context: Optional[List[str]], path: List[str]):
        """One selection call over the numbered candidates. Returns
        ``(kind, candidate|None, confidence|None)`` where kind is ``pick``,
        ``none`` (model chose none), ``low`` (pick below min_conf), ``invalid``
        (unparseable / out of range / code not in the list) or ``llm_error``."""
        cfg = self.cfg
        listing = "\n".join(f"{i}. {c.code} - {c.description}" for i, c in enumerate(cands, 1))
        prompt = (_select_prompt()
                  .replace("{term}", term)
                  .replace("{status}", status)
                  .replace("{evidence}", _short(evidence or term, 400))
                  .replace("{other_conditions}", ", ".join(context) if context else "none")
                  .replace("{candidates}", listing))
        try:
            raw = self.client.complete(_SELECT_SYSTEM, prompt)  # type: ignore[union-attr]
        except LLMError as e:
            path.append(f"llm_error:{_short(e, 80)}")
            return "llm_error", None, None

        pick = self._parse_selection(raw)
        if pick is None:
            path.append("llm_select:unparseable")
            return "invalid", None, None

        index, conf, reason, claimed_code = pick
        conf_s = f"{conf:.2f}" if conf is not None else "none"
        if index is None:
            path.append(f"llm_select:none conf={conf_s} reason={_short(reason)}")
            return "none", None, None
        if not (1 <= index <= len(cands)):
            path.append(f"llm_select:index_out_of_range:{index}")
            return "invalid", None, None

        chosen = cands[index - 1]
        path.append(f"llm_select:{index}={chosen.code} conf={conf_s} reason={_short(reason)}")
        if claimed_code is not None and claimed_code.upper() != chosen.code.upper():
            # The model named a code that is not the candidate at its index:
            # treat it as a hallucinated code and reject the pick.
            path.append(f"reject:code_not_in_candidates:{_short(claimed_code, 20)}")
            return "invalid", None, None
        if conf is None or conf < cfg.icd10_min_conf:
            path.append(f"reject:low_confidence<{cfg.icd10_min_conf}")
            return "low", None, conf
        return "pick", chosen, conf

    def _rewrite(self, term: str, status: str, evidence: Optional[str],
                 tried: List[str], path: List[str]) -> List[str]:
        """Ask the LLM once for up to 3 ICD-10-CM search phrases with the same
        meaning as the term. Phrases that look like codes, repeat a query
        already run, or are overlong are discarded."""
        prompt = (_rewrite_prompt()
                  .replace("{term}", term)
                  .replace("{status}", status)
                  .replace("{evidence}", _short(evidence or term, 400)))
        try:
            raw = self.client.complete(_SELECT_SYSTEM, prompt)  # type: ignore[union-attr]
        except LLMError as e:
            path.append(f"rewrite:llm_error:{_short(e, 80)}")
            return []
        m = _JSON_OBJ.search(raw or "")
        try:
            data = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            data = None
        items = data.get("queries") if isinstance(data, dict) else None
        if not isinstance(items, list):
            path.append("rewrite:unparseable")
            return []
        seen = {q.lower() for q in tried}
        out: List[str] = []
        for q in items:
            if not isinstance(q, str):
                continue
            q = " ".join(q.split())
            if not q or len(q) > _REWRITE_MAX_CHARS or q.lower() in seen:
                continue
            if _CODE_LIKE.match(q):
                path.append(f"rewrite:rejected_code_like:{_short(q, 20)}")
                continue
            seen.add(q.lower())
            out.append(q)
            if len(out) == _REWRITE_MAX:
                break
        path.append("rewrite:" + (" | ".join(out) if out else "none"))
        return out

    @staticmethod
    def _parse_selection(raw: str):
        """Parse ``{"index", "confidence", "reason"}``. Returns
        ``(index|None, confidence|None, reason, claimed_code|None)``, or None if
        the output is not a usable JSON object. A ``code`` field, if the model adds
        one, is kept only so it can be checked against the candidate at ``index``."""
        m = _JSON_OBJ.search(raw or "")
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict) or "index" not in data:
            return None
        idx = data.get("index")
        if idx is not None:
            if isinstance(idx, bool):
                return None
            if isinstance(idx, float) and idx.is_integer():
                idx = int(idx)
            if not isinstance(idx, int):
                try:
                    idx = int(str(idx).strip())
                except ValueError:
                    return None
        conf = data.get("confidence")
        try:
            conf = None if conf is None else max(0.0, min(1.0, float(conf)))
        except (TypeError, ValueError):
            conf = None
        code = data.get("code")
        code = str(code).strip() if code not in (None, "") else None
        return idx, conf, str(data.get("reason") or ""), code

    # -------------------------------------------------------- deterministic
    def resolve_deterministic(self, term: str, tools: Icd10Tools,
                              code_type: str = "CM") -> ICD10Suggestion:
        """The original string-match coder: search NLM, accept the best lexical match
        above icd10_min_conf, else abstain. No LLM."""
        cfg = self.cfg
        path: List[str] = []
        code_system = "ICD-10-CM" if code_type == "CM" else "ICD-10-PCS"

        if code_type == "PCS" and not tools.supports_pcs:
            path.append("pcs_unsupported")
            return self._abstain(term, path, code_system=None)

        term_calls = 0

        def can_call() -> bool:
            """True while both the per-term and the per-note tool-call budgets allow a call."""
            return (term_calls < cfg.max_icd10_tool_calls_per_term
                    and tools.calls < cfg.max_icd10_tool_calls_per_note)

        def search(q: str) -> Optional[Candidate]:
            """Best-matching NLM hit for ``q``, counted against the budgets."""
            nonlocal term_calls
            if not can_call():
                path.append("budget_exhausted")
                return None
            term_calls += 1
            res = tools.search_codes(q, code_type=code_type)
            path.append(f"search:{q}")
            return res[0] if res else None

        # 1) direct search
        best = search(term)

        # 2) broaden: drop modifiers
        if (best is None or best.score < cfg.icd10_accept_threshold):
            broadened = re.sub(r"\s+", " ", _QUALIFIERS.sub("", term)).strip()
            if broadened and broadened.lower() != term.lower() and can_call():
                path.append("broaden:drop_modifier")
                cand = search(broadened)
                if cand and (best is None or cand.score > best.score):
                    best = cand

        # 3) broaden: head noun
        if (best is None or best.score < cfg.icd10_accept_threshold):
            head = term.split()[-1] if term.split() else term
            if head.lower() != term.lower() and can_call():
                path.append("broaden:head_noun")
                cand = search(head)
                if cand and (best is None or cand.score > best.score):
                    best = cand

        # abstain on weak / no candidate
        if best is None or best.score < cfg.icd10_min_conf:
            return self._abstain(term, path, conf=(best.score if best else 0.0),
                                 code_system=code_system)

        # validate before returning (validated codes only)
        if not can_call():
            path.append("budget_exhausted")
            return self._abstain(term, path, conf=best.score, code_system=code_system)
        term_calls += 1
        valid = tools.validate_code(best.code)
        path.append(f"validate:{best.code}:{'ok' if valid else 'invalid'}")
        if not valid:
            return self._abstain(term, path, conf=best.score, code_system=code_system)

        needs_review = best.score < cfg.icd10_accept_threshold
        path.append("accept:needs_review" if needs_review else "accept")
        return ICD10Suggestion(
            source_term=term, code=best.code, description=best.description,
            code_system=code_system, confidence=best.score, needs_review=needs_review,
            resolution_path=path,
        )

    def code_result(self, result: ExtractionResult) -> Tuple[List[ICD10Suggestion], int]:
        """Code each diagnosis and history item (CM) and procedure (PCS) once, skipping negated and
        family-history facts.
        Returns the suggestions and the number of tool calls used."""
        tools = Icd10Tools(self.source)
        out: List[ICD10Suggestion] = []
        seen = set()

        def handle(facts: List[ClinicalFact], code_type: str) -> None:
            """Code each codeable fact in ``facts`` that was not coded already."""
            for f in facts:
                # Never code negated / family-history facts, regardless of type:
                # doing so would misrepresent the patient's record.
                if f.status not in _CODEABLE:
                    continue
                key = (f.text.lower(), code_type)
                if key in seen:
                    continue
                seen.add(key)
                others = [t for t in terms if t.lower() != f.text.lower()]
                sug = self.resolve(f.text, tools, code_type=code_type,
                                   evidence=f.evidence.text, status=f.status.value,
                                   context=others)
                # A combination code can cover two documented terms; record it
                # so the second entry reads as shared, not as a duplicate.
                if sug.code:
                    for prev in out:
                        if prev.code and prev.code.upper() == sug.code.upper():
                            sug.resolution_path.append(f"shared_code_with:{prev.source_term}")
                            break
                out.append(sug)

        cm_facts = [f for f in list(result.diagnosis) + list(result.medical_history)
                    if f.status in _CODEABLE]
        terms: List[str] = []
        for f in cm_facts:
            if f.text.lower() not in {t.lower() for t in terms}:
                terms.append(f.text)
        handle(cm_facts, "CM")
        terms = []
        handle(list(result.procedures), "PCS")
        return out, tools.calls
