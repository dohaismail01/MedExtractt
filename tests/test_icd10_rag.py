"""ICD-10 RAG stage: retrieve -> LLM select -> validate, with a mocked LLM.

The LLM may only choose among the retrieved candidates; anything else (index out
of range, null pick, low confidence, a code that is not the listed candidate) must
end in abstention (code=None, needs_review=True). No network: fake source + a
scripted client.
"""

import json

from conftest import ScriptedClient

from medextract.config import get_settings
from medextract.icd10.agent import Icd10Agent
from medextract.icd10.source import Candidate
from medextract.icd10.tools import Icd10Tools
from medextract.llm.base import LLMError
from medextract.schemas import ClinicalFact, Evidence, ExtractionResult, Status

DM_CANDS = [
    Candidate("E11.9", "Type 2 diabetes mellitus without complications", 0.9),
    Candidate("E11.65", "Type 2 diabetes mellitus with hyperglycemia", 0.85),
    Candidate("E11.8", "Type 2 diabetes mellitus with unspecified complications", 0.7),
]
TERM = "type 2 diabetes mellitus with hyperglycemia"
EVIDENCE = "Diagnosis: type 2 diabetes mellitus with hyperglycemia"


class _Source:
    supports_pcs = False

    def __init__(self, results, valid):
        self.results = results
        self.valid = {c.upper() for c in valid}
        self.validated = []

    def search(self, query, code_type="CM", limit=5):
        return list(self.results.get(query.lower(), []))[:limit]

    def lookup(self, code):
        return Candidate(code, "desc", 1.0) if code.upper() in self.valid else None

    def validate(self, code):
        self.validated.append(code)
        return code.upper() in self.valid

    def get_category(self, code):
        return []


def _rag_cfg(**kw):
    return get_settings().model_copy(update={"icd10_mode": "rag", **kw})


def _run(llm_output, results=None, valid=None, **cfg_kw):
    src = _Source(results if results is not None else {TERM: DM_CANDS},
                  valid if valid is not None else {"E11.9", "E11.65", "E11.8"})
    client = ScriptedClient([llm_output])
    agent = Icd10Agent(source=src, cfg=_rag_cfg(**cfg_kw), client=client)
    return agent.resolve(TERM, Icd10Tools(src), evidence=EVIDENCE), client, src


def test_valid_pick_selects_specific_candidate():
    c, client, src = _run({"index": 2, "confidence": 0.92, "reason": "hyperglycemia stated"})
    assert c.code == "E11.65" and c.needs_review is False
    assert c.description == "Type 2 diabetes mellitus with hyperglycemia"
    assert c.confidence == 0.92
    assert client.calls == 1
    assert src.validated == ["E11.65"]  # pick is re-validated
    path = c.resolution_path
    assert path[0] == "mode:rag"
    assert any(p.startswith("candidates:1=E11.9") for p in path)
    assert any(p.startswith("llm_select:2=E11.65") and "hyperglycemia stated" in p for p in path)
    assert path[-1] == "accept"


def test_prompt_contains_term_evidence_and_numbered_candidates():
    class Capture(ScriptedClient):
        def complete(self, system, user):
            self.user = user
            return super().complete(system, user)

    src = _Source({TERM: DM_CANDS}, {"E11.65"})
    client = Capture([{"index": 2, "confidence": 0.9, "reason": "x"}])
    Icd10Agent(source=src, cfg=_rag_cfg(), client=client).resolve(
        TERM, Icd10Tools(src), evidence=EVIDENCE)
    assert EVIDENCE in client.user
    assert "1. E11.9" in client.user and "2. E11.65" in client.user
    assert "{candidates}" not in client.user and "<!--" not in client.user


def test_out_of_range_index_abstains():
    c, _, src = _run({"index": 7, "confidence": 0.95, "reason": "x"})
    assert c.code is None and c.needs_review is True
    assert "llm_select:index_out_of_range:7" in c.resolution_path
    assert src.validated == []


def test_zero_index_abstains():
    c, _, _ = _run({"index": 0, "confidence": 0.95, "reason": "x"})
    assert c.code is None and c.needs_review is True


def test_null_pick_abstains():
    c, _, _ = _run({"index": None, "confidence": 0.0, "reason": "none fit"})
    assert c.code is None and c.needs_review is True
    assert any(p.startswith("llm_select:none") for p in c.resolution_path)
    assert c.resolution_path[-1] == "abstain"


def test_low_confidence_abstains():
    c, _, src = _run({"index": 2, "confidence": 0.4, "reason": "unsure"})
    assert c.code is None and c.needs_review is True
    assert c.confidence == 0.4
    assert any(p.startswith("reject:low_confidence") for p in c.resolution_path)
    assert src.validated == []


def test_min_conf_is_configurable():
    c, _, _ = _run({"index": 2, "confidence": 0.4, "reason": "x"}, icd10_min_conf=0.3)
    assert c.code == "E11.65" and c.needs_review is True  # below accept threshold


def test_hallucinated_code_not_in_candidates_is_rejected():
    # The model names a code that was never retrieved. It must not be emitted.
    c, _, src = _run({"index": 2, "code": "E11.649", "confidence": 0.97, "reason": "x"})
    assert c.code is None and c.needs_review is True
    assert any(p.startswith("reject:code_not_in_candidates") for p in c.resolution_path)
    assert src.validated == []


def test_code_without_index_is_rejected():
    c, _, _ = _run({"code": "E11.65", "confidence": 0.97, "reason": "x"})
    assert c.code is None and c.needs_review is True
    assert "llm_select:unparseable" in c.resolution_path


def test_unparseable_output_abstains():
    c, _, _ = _run("I think it is E11.65")
    assert c.code is None and c.needs_review is True


def test_pick_that_fails_validation_abstains():
    c, _, _ = _run({"index": 2, "confidence": 0.9, "reason": "x"}, valid={"E11.9"})
    assert c.code is None
    assert "validate:E11.65:invalid" in c.resolution_path


def test_no_candidates_abstains_without_llm_call():
    c, client, _ = _run({"index": 1, "confidence": 1.0, "reason": "x"}, results={})
    assert c.code is None and c.needs_review is True
    assert client.calls == 0


def test_top_k_limits_candidates():
    c, _, _ = _run({"index": 3, "confidence": 0.9, "reason": "x"}, icd10_top_k=2)
    assert c.code is None  # only 2 candidates offered, index 3 is out of range
    cand_line = next(p for p in c.resolution_path if p.startswith("candidates:"))
    assert "3=" not in cand_line


def test_llm_error_falls_back_to_deterministic():
    class Boom:
        name = "boom"

        def complete(self, system, user):
            raise LLMError("rate limited")

    src = _Source({"pneumonia": [Candidate("J18.9", "Pneumonia, unspecified organism", 1.0)]},
                  {"J18.9"})
    c = Icd10Agent(source=src, cfg=_rag_cfg(), client=Boom()).resolve(
        "pneumonia", Icd10Tools(src), evidence="Diagnosis: pneumonia")
    assert c.code == "J18.9"
    assert "fallback:deterministic" in c.resolution_path


def test_deterministic_mode_makes_no_llm_call():
    src = _Source({TERM: DM_CANDS}, {"E11.9", "E11.65", "E11.8"})
    client = ScriptedClient([{"index": 2, "confidence": 0.9, "reason": "x"}])
    cfg = get_settings().model_copy(update={"icd10_mode": "deterministic"})
    Icd10Agent(source=src, cfg=cfg, client=client).resolve(TERM, Icd10Tools(src))
    assert client.calls == 0


def test_code_result_sends_evidence_and_never_symptoms():
    class Capture(ScriptedClient):
        prompts = []

        def complete(self, system, user):
            self.prompts.append(user)
            return super().complete(system, user)

    src = _Source({TERM: DM_CANDS}, {"E11.65"})
    client = Capture([json.dumps({"index": 2, "confidence": 0.9, "reason": "x"})])
    ev = Evidence(text=EVIDENCE, start=0, end=len(EVIDENCE))
    r = ExtractionResult(
        symptoms=[ClinicalFact(text="polyuria", status=Status.PRESENT, evidence=ev)],
        diagnosis=[ClinicalFact(text=TERM, status=Status.PRESENT, evidence=ev)],
    )
    codes, _ = Icd10Agent(source=src, cfg=_rag_cfg(), client=client).code_result(r)
    assert [c.source_term for c in codes] == [TERM]
    assert codes[0].code == "E11.65"
    assert len(client.prompts) == 1 and EVIDENCE in client.prompts[0]


def test_per_note_bound_still_enforced_in_rag():
    terms = ["pneumonia", "asthma", "sepsis"]
    src = _Source({t: [Candidate("X1", t, 1.0)] for t in terms}, {"X1"})
    client = ScriptedClient([{"index": 1, "confidence": 0.9, "reason": "x"}])
    cfg = _rag_cfg(max_icd10_tool_calls_per_note=2)
    ev = Evidence(text="t", start=0, end=1)
    r = ExtractionResult(diagnosis=[ClinicalFact(text=t, evidence=ev) for t in terms])
    _, calls = Icd10Agent(source=src, cfg=cfg, client=client).code_result(r)
    assert calls <= 2


def test_sparse_exact_hit_is_merged_with_core_term_candidates():
    # The exact term returns one code; the "with ..." clause is dropped to fetch
    # close alternatives so the LLM chooses between specific and generic codes.
    results = {
        TERM: [DM_CANDS[1]],
        "type 2 diabetes mellitus": [DM_CANDS[0], DM_CANDS[1], DM_CANDS[2]],
    }
    c, _, _ = _run({"index": 1, "confidence": 0.95, "reason": "hyperglycemia stated"},
                   results=results)
    assert "broaden:core_term" in c.resolution_path
    cand_line = next(p for p in c.resolution_path if p.startswith("candidates:"))
    assert cand_line.startswith("candidates:1=E11.65") and "2=E11.9" in cand_line
    assert "3=E11.8" in cand_line and cand_line.count("E11.65") == 1
    assert c.code == "E11.65"


# ---------------------------------------------------------------- combination codes
HG_CANDS = [
    Candidate("R73.9", "Hyperglycemia, unspecified", 0.9),
    Candidate("E11.65", "Type 2 diabetes mellitus with hyperglycemia", 0.8),
]


class _Capture(ScriptedClient):
    def __init__(self, outputs):
        super().__init__(outputs)
        self.prompts = []

    def complete(self, system, user):
        self.prompts.append(user)
        return super().complete(system, user)


def _split_note(*facts):
    ev = Evidence(text="t", start=0, end=1)
    return ExtractionResult(diagnosis=[ClinicalFact(text=t, status=s, evidence=ev)
                                       for t, s in facts])


def test_prompt_lists_other_documented_conditions():
    dm = "type 2 diabetes mellitus"
    src = _Source({dm: DM_CANDS, "hyperglycemia": HG_CANDS}, {"E11.65"})
    client = _Capture([{"index": 2, "confidence": 0.9, "reason": "combination"},
                       {"index": 2, "confidence": 0.9, "reason": "combination"}])
    r = _split_note((dm, Status.PRESENT), ("hyperglycemia", Status.PRESENT),
                    ("asthma", Status.NEGATED))
    Icd10Agent(source=src, cfg=_rag_cfg(), client=client).code_result(r)
    assert "Other conditions documented in this note: hyperglycemia" in client.prompts[0]
    assert "Other conditions documented in this note: type 2 diabetes mellitus" in client.prompts[1]
    # negated conditions are not offered as combination partners
    assert all("asthma" not in p for p in client.prompts)


def test_single_condition_prompt_says_none():
    client = _Capture([{"index": 1, "confidence": 0.9, "reason": "x"}])
    src = _Source({TERM: DM_CANDS}, {"E11.9"})
    Icd10Agent(source=src, cfg=_rag_cfg(), client=client).code_result(
        _split_note((TERM, Status.PRESENT)))
    assert "Other conditions documented in this note: none" in client.prompts[0]


def test_shared_combination_code_is_recorded():
    dm = "type 2 diabetes mellitus"
    src = _Source({dm: DM_CANDS, "hyperglycemia": HG_CANDS}, {"E11.65"})
    client = _Capture([{"index": 2, "confidence": 0.9, "reason": "combination"},
                       {"index": 2, "confidence": 0.9, "reason": "combination"}])
    codes, _ = Icd10Agent(source=src, cfg=_rag_cfg(), client=client).code_result(
        _split_note((dm, Status.PRESENT), ("hyperglycemia", Status.PRESENT)))
    assert [c.code for c in codes] == ["E11.65", "E11.65"]
    assert not any(p.startswith("shared_code_with") for p in codes[0].resolution_path)
    assert codes[1].resolution_path[-1] == f"shared_code_with:{dm}"
