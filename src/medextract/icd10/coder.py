"""ICD-10 stage: retrieval-augmented selection with a deterministic fallback.

Two modes (``MEDEXTRACT_ICD10_MODE``):

* ``rag`` (default) - retrieve -> LLM select -> validate. For each validated
  diagnosis term the top-k ICD-10-CM candidates are retrieved from the live NLM
  service; the LLM sees the term, its evidence span and the numbered candidate
  list, plus the other conditions coded from the same note so it can pick a
  combination code (e.g. E11.65 for diabetes + hyperglycemia) (prompt
  ``select_prompt.md``), and returns ``{"index", "confidence",
  "reason"}``. The pick is rejected unless the index is in range, the confidence
  is at least ``MEDEXTRACT_ICD10_MIN_CONF`` and the code re-validates. The LLM
  can only choose among retrieved codes; it cannot introduce one.
* ``deterministic`` - the original bounded string-match coder (no LLM). Also used
  as the fallback when no LLM client is available or the selection call errors.

Neither mode can create clinical facts: both only resolve already-validated
terms. Every step is recorded in ``resolution_path``; tool calls are capped
per-term and per-note. Abstention (code=null, needs_review=true) is a success
mode, not a failure.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

from ..core.config import Settings
from ..llm.client import LLMClient, LLMError
from ..core.schemas import ClinicalFact, ExtractionResult, ICD10Suggestion, Status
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
_SELECT_SYSTEM = "You output only valid JSON. No markdown, no commentary."
_JSON_OBJ = re.compile(r"\{.*\}", re.S)


@lru_cache
def _select_prompt() -> str:
    # drop the leading HTML version comment; it is for humans, not the model
    lines = (Path(__file__).resolve().parent / "select_prompt.md").read_text(encoding="utf-8").splitlines()
    return "\n".join(l for l in lines if not l.lstrip().startswith("<!--")).strip()


def _short(text: object, n: int = 160) -> str:
    out = " ".join(str(text).split())
    return out if len(out) <= n else out[: n - 3] + "..."


class Icd10Coder:
    def __init__(self, source: Optional[Icd10Source] = None, cfg: Optional[Settings] = None,
                 client: Optional[LLMClient] = None):
        from ..core.config import settings as default
        self.cfg = cfg or default
        self.source = source or get_source(self.cfg.icd10_backend)
        # The LLM used for RAG selection. Without one, RAG mode falls back to
        # the deterministic path.
        self.client = client

    @property
    def mode(self) -> str:
        if self.cfg.icd10_mode == "rag" and self.client is not None:
            return "rag"
        return "deterministic"

    def _abstain(self, term: str, path: List[str], conf: float = 0.0,
                 code_system: Optional[str] = None) -> ICD10Suggestion:
        path.append("abstain")
        return ICD10Suggestion(source_term=term, code=None, confidence=conf,
                               needs_review=True, code_system=code_system,
                               resolution_path=path)

    def resolve(self, term: str, tools: Icd10Tools, code_type: str = "CM",
                evidence: Optional[str] = None, status: str = "present",
                context: Optional[List[str]] = None) -> ICD10Suggestion:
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
            return (term_calls < cfg.max_icd10_tool_calls_per_term
                    and tools.calls < cfg.max_icd10_tool_calls_per_note)

        def retrieve(q: str) -> List[Candidate]:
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
        if not cands:
            return self._abstain(term, path, code_system=code_system)

        path.append("candidates:" + " | ".join(
            f"{i}={c.code} {_short(c.description, 80)}" for i, c in enumerate(cands, 1)))

        # 2) Augment + generate: the LLM picks from the numbered list only.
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
            # LLM unavailable -> keep the original deterministic path as fallback.
            path.append(f"llm_error:{_short(e, 80)}")
            path.append("fallback:deterministic")
            det = self.resolve_deterministic(term, tools, code_type=code_type)
            det.resolution_path = path + det.resolution_path
            return det

        # 3) Validate the selection.
        pick = self._parse_selection(raw)
        if pick is None:
            path.append("llm_select:unparseable")
            return self._abstain(term, path, code_system=code_system)

        index, conf, reason, claimed_code = pick
        conf_s = f"{conf:.2f}" if conf is not None else "none"
        if index is None:
            path.append(f"llm_select:none conf={conf_s} reason={_short(reason)}")
            return self._abstain(term, path, conf=0.0, code_system=code_system)
        if not (1 <= index <= len(cands)):
            path.append(f"llm_select:index_out_of_range:{index}")
            return self._abstain(term, path, code_system=code_system)

        chosen = cands[index - 1]
        path.append(f"llm_select:{index}={chosen.code} conf={conf_s} reason={_short(reason)}")
        if claimed_code is not None and claimed_code.upper() != chosen.code.upper():
            # The model named a code that is not the candidate at its index:
            # treat it as a hallucinated code and reject the pick.
            path.append(f"reject:code_not_in_candidates:{_short(claimed_code, 20)}")
            return self._abstain(term, path, code_system=code_system)
        if conf is None or conf < cfg.icd10_min_conf:
            path.append(f"reject:low_confidence<{cfg.icd10_min_conf}")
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
        cfg = self.cfg
        path: List[str] = []
        code_system = "ICD-10-CM" if code_type == "CM" else "ICD-10-PCS"

        if code_type == "PCS" and not tools.supports_pcs:
            path.append("pcs_unsupported")
            return self._abstain(term, path, code_system=None)

        term_calls = 0

        def can_call() -> bool:
            return (term_calls < cfg.max_icd10_tool_calls_per_term
                    and tools.calls < cfg.max_icd10_tool_calls_per_note)

        def search(q: str) -> Optional[Candidate]:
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
        if best is None or best.score < cfg.icd10_confidence_threshold:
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
        tools = Icd10Tools(self.source)
        out: List[ICD10Suggestion] = []
        seen = set()

        def handle(facts: List[ClinicalFact], code_type: str) -> None:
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
