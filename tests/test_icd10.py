"""ICD-10 tests: NLM source, retrieval tools, the RAG coder and the deterministic fallback."""

import json

import httpx

from conftest import FakeIcd10Source, ScriptedClient
from medextract.config import get_settings
from medextract.icd10 import source as source_mod
from medextract.icd10.coder import Icd10Coder
from medextract.icd10.source import Candidate, Icd10Tools, NlmOnlineSource, get_source
from medextract.llm import LLMError
from medextract.schemas import ClinicalFact, Evidence, ExtractionResult, Status


def _fact(text, status=Status.PRESENT):
    return ClinicalFact(text=text, status=status, evidence=Evidence(text=text, start=0, end=len(text)))


def source():
    return FakeIcd10Source()


def coder():
    return Icd10Coder(source=source())


def test_resolve_direct_accept():
    tools = Icd10Tools(source())
    c = coder().resolve("hypertension", tools)
    assert c.code == "I10" and c.needs_review is False
    assert c.code_system == "ICD-10-CM"
    assert c.resolution_path[0] == "search:hypertension"
    assert any(p.startswith("validate:I10:ok") for p in c.resolution_path)
    assert c.resolution_path[-1] == "accept"


def test_resolve_alias():
    tools = Icd10Tools(source())
    assert coder().resolve("afib", tools).code == "I48.91"


def test_resolve_broaden_drop_modifier():
    tools = Icd10Tools(source())
    c = coder().resolve("acute myocardial infarction", tools)
    assert c.code == "I21.9"


def test_resolve_abstains_unknown():
    tools = Icd10Tools(source())
    c = coder().resolve("xyzzy nonsense condition", tools)
    assert c.code is None and c.needs_review is True
    assert c.resolution_path[-1] == "abstain"


def test_per_term_call_bound():
    cfg = get_settings()
    tools = Icd10Tools(source())
    c = coder().resolve("some entirely unknown disorder here", tools)
    searches = [p for p in c.resolution_path if p.startswith("search:")]
    assert len(searches) <= cfg.max_icd10_tool_calls_per_term


def test_resolution_path_is_recorded():
    c = coder().resolve("hypertension", Icd10Tools(source()))
    assert c.resolution_path and c.resolution_path[0].startswith("search:")


def test_coding_is_suggestion_confidence_and_review_present():
    c = coder().resolve("hypertension", Icd10Tools(source()))
    assert 0.0 <= c.confidence <= 1.0
    assert isinstance(c.needs_review, bool)


def test_procedures_abstain_no_online_pcs():
    tools = Icd10Tools(source())
    assert tools.supports_pcs is False
    c = coder().resolve("appendectomy", tools, code_type="PCS")
    assert c.code is None and c.needs_review is True
    assert "pcs_unsupported" in c.resolution_path


def test_code_result_procedures_abstain():
    r = ExtractionResult(procedures=[_fact("colonoscopy")])
    codes, _ = coder().code_result(r)
    assert len(codes) == 1
    assert codes[0].code is None and codes[0].needs_review is True


def test_code_result_skips_negated_and_family():
    r = ExtractionResult(
        diagnosis=[_fact("hypertension", status=Status.NEGATED)],
        medical_history=[_fact("diabetes", status=Status.FAMILY_HISTORY)],
    )
    codes, _ = coder().code_result(r)
    assert codes == []


def test_code_result_codes_present():
    r = ExtractionResult(diagnosis=[_fact("pneumonia")])
    codes, calls = coder().code_result(r)
    assert len(codes) == 1 and codes[0].code == "J18.9"
    assert calls >= 1


def test_note_ceiling_enforced():
    cfg = get_settings().model_copy(update={"max_icd10_tool_calls_per_note": 2})
    a = Icd10Coder(source=source(), cfg=cfg)
    r = ExtractionResult(diagnosis=[_fact("pneumonia"), _fact("asthma"), _fact("sepsis")])
    _, calls = a.code_result(r)
    assert calls <= 2


class _FakeSource:
    supports_pcs = False

    def __init__(self, results, valid_codes):
        self._results = results
        self._valid = {c.upper() for c in valid_codes}
        self.searches = []

    def search(self, query, code_type="CM", limit=5):
        self.searches.append(query)
        return list(self._results.get(query.lower(), []))

    def lookup(self, code):
        return Candidate(code, "desc", 1.0) if code.upper() in self._valid else None

    def validate(self, code):
        return code.upper() in self._valid


def test_strong_candidate_accepted():
    src = _FakeSource({"pneumonia": [Candidate("J18.9", "Pneumonia", 0.95)]}, {"J18.9"})
    c = Icd10Coder(source=src).resolve("pneumonia", Icd10Tools(src))
    assert c.code == "J18.9" and c.needs_review is False
    assert c.resolution_path[-1] == "accept"


def test_multiple_candidates_best_is_selected():
    src = _FakeSource({"sepsis": [
        Candidate("A41.9", "Sepsis, unspecified", 0.93),
        Candidate("A41.50", "Gram-negative sepsis", 0.72),
    ]}, {"A41.9", "A41.50"})
    c = Icd10Coder(source=src).resolve("sepsis", Icd10Tools(src))
    assert c.code == "A41.9"


def test_weak_result_triggers_broader_search():
    src = _FakeSource({
        "acute bronchitis": [Candidate("J20.9", "Acute bronchitis", 0.55)],
        "bronchitis": [Candidate("J40", "Bronchitis", 0.9)],
    }, {"J20.9", "J40"})
    c = Icd10Coder(source=src).resolve("acute bronchitis", Icd10Tools(src))
    assert any("broaden" in p for p in c.resolution_path)


def test_invalid_code_is_rejected_coder_abstains():
    src = _FakeSource({"madeupitis": [Candidate("ZZ.99", "bogus", 0.99)]}, valid_codes=set())
    c = Icd10Coder(source=src).resolve("madeupitis", Icd10Tools(src))
    assert c.code is None and c.needs_review is True
    assert any(p.startswith("validate:ZZ.99:invalid") for p in c.resolution_path)


def test_low_confidence_yields_null_and_needs_review():
    src = _FakeSource({"vague complaint": [Candidate("R69", "Illness unspecified", 0.3)]}, {"R69"})
    c = Icd10Coder(source=src).resolve("vague complaint", Icd10Tools(src))
    assert c.code is None and c.needs_review is True and c.confidence < 0.6


def test_coder_never_invents_code_when_no_candidates():
    src = _FakeSource({}, valid_codes=set())
    c = Icd10Coder(source=src).resolve("anything", Icd10Tools(src))
    assert c.code is None and c.needs_review is True


def _fake_nlm_response(monkeypatch, payload):
    def fake_get(url, params=None, timeout=None):
        return httpx.Response(200, json=payload, request=httpx.Request("GET", url))
    monkeypatch.setattr(source_mod.httpx, "get", fake_get)


def test_nlm_search_parses_response(monkeypatch):
    _fake_nlm_response(monkeypatch, [1, ["I10"], None, [["I10", "Essential (primary) hypertension"]]])
    hits = NlmOnlineSource().search("hypertension")
    assert hits and hits[0].code == "I10"
    assert "hypertension" in hits[0].description.lower()


def test_nlm_validate_and_lookup(monkeypatch):
    _fake_nlm_response(monkeypatch, [1, ["E11.9"], None, [["E11.9", "Type 2 diabetes mellitus without complications"]]])
    src = NlmOnlineSource()
    assert src.validate("E11.9") is True
    assert src.lookup("E11.9").code == "E11.9"


def test_nlm_no_pcs():
    # there is no online ICD-10-PCS service -> PCS search returns nothing
    assert NlmOnlineSource().supports_pcs is False
    assert NlmOnlineSource().search("appendectomy", code_type="PCS") == []


def test_nlm_returns_empty_on_network_error_no_fallback(monkeypatch):
    def boom(url, params=None, timeout=None):
        raise httpx.ConnectError("offline")
    monkeypatch.setattr(source_mod.httpx, "get", boom)
    # online-only: on failure there is NO local fallback -> empty -> coder abstains
    assert NlmOnlineSource().search("hypertension") == []


def test_get_source_is_online():
    assert isinstance(get_source(), NlmOnlineSource)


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
        self.searches = []

    def search(self, query, code_type="CM", limit=5):
        self.searches.append(query)
        return list(self.results.get(query.lower(), []))[:limit]

    def lookup(self, code):
        return Candidate(code, "desc", 1.0) if code.upper() in self.valid else None

    def validate(self, code):
        self.validated.append(code)
        return code.upper() in self.valid


def _rag_cfg(**kw):
    # Query rewriting and the generic-code probe are off here so these tests pin
    # the selection step alone; the rewrite and probe tests below turn them on.
    return get_settings().model_copy(update={"icd10_mode": "rag", "icd10_rewrite": False,
                                             "icd10_generic_probe": False, **kw})


def _run(llm_output, results=None, valid=None, **cfg_kw):
    src = _Source(results if results is not None else {TERM: DM_CANDS},
                  valid if valid is not None else {"E11.9", "E11.65", "E11.8"})
    client = ScriptedClient([llm_output])
    coder = Icd10Coder(source=src, cfg=_rag_cfg(**cfg_kw), client=client)
    return coder.resolve(TERM, Icd10Tools(src), evidence=EVIDENCE), client, src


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
    Icd10Coder(source=src, cfg=_rag_cfg(), client=client).resolve(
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
    c = Icd10Coder(source=src, cfg=_rag_cfg(), client=Boom()).resolve(
        "pneumonia", Icd10Tools(src), evidence="Diagnosis: pneumonia")
    assert c.code == "J18.9"
    assert "fallback:deterministic" in c.resolution_path


def test_deterministic_mode_makes_no_llm_call():
    src = _Source({TERM: DM_CANDS}, {"E11.9", "E11.65", "E11.8"})
    client = ScriptedClient([{"index": 2, "confidence": 0.9, "reason": "x"}])
    cfg = get_settings().model_copy(update={"icd10_mode": "deterministic"})
    Icd10Coder(source=src, cfg=cfg, client=client).resolve(TERM, Icd10Tools(src))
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
    codes, _ = Icd10Coder(source=src, cfg=_rag_cfg(), client=client).code_result(r)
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
    _, calls = Icd10Coder(source=src, cfg=cfg, client=client).code_result(r)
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
    Icd10Coder(source=src, cfg=_rag_cfg(), client=client).code_result(r)
    assert "Other conditions documented in this note: hyperglycemia" in client.prompts[0]
    assert "Other conditions documented in this note: type 2 diabetes mellitus" in client.prompts[1]
    # negated conditions are not offered as combination partners
    assert all("asthma" not in p for p in client.prompts)


def test_single_condition_prompt_says_none():
    client = _Capture([{"index": 1, "confidence": 0.9, "reason": "x"}])
    src = _Source({TERM: DM_CANDS}, {"E11.9"})
    Icd10Coder(source=src, cfg=_rag_cfg(), client=client).code_result(
        _split_note((TERM, Status.PRESENT)))
    assert "Other conditions documented in this note: none" in client.prompts[0]


def test_shared_combination_code_is_recorded():
    dm = "type 2 diabetes mellitus"
    src = _Source({dm: DM_CANDS, "hyperglycemia": HG_CANDS}, {"E11.65"})
    client = _Capture([{"index": 2, "confidence": 0.9, "reason": "combination"},
                       {"index": 2, "confidence": 0.9, "reason": "combination"}])
    codes, _ = Icd10Coder(source=src, cfg=_rag_cfg(), client=client).code_result(
        _split_note((dm, Status.PRESENT), ("hyperglycemia", Status.PRESENT)))
    assert [c.code for c in codes] == ["E11.65", "E11.65"]
    assert not any(p.startswith("shared_code_with") for p in codes[0].resolution_path)
    assert codes[1].resolution_path[-1] == f"shared_code_with:{dm}"


# ---------------------------------------------------------------- query rewriting
HBP = "high blood pressure"
HBP_CANDS = [Candidate("R03.0", "Elevated blood-pressure reading, without diagnosis of hypertension", 0.7)]
HTN_CANDS = [Candidate("I10", "Essential (primary) hypertension", 0.95)]
HBP_RESULTS = {HBP: HBP_CANDS, "essential hypertension": HTN_CANDS}
HBP_VALID = {"R03.0", "I10"}


def _rewrite_run(outputs, results=None, valid=None, **cfg_kw):
    src = _Source(results if results is not None else HBP_RESULTS,
                  valid if valid is not None else HBP_VALID)
    client = _Capture(outputs)
    cfg = _rag_cfg(icd10_rewrite=True, **cfg_kw)
    c = Icd10Coder(source=src, cfg=cfg, client=client).resolve(
        HBP, Icd10Tools(src), evidence="History of high blood pressure")
    return c, client, src


def test_rewrite_finds_the_code_after_none():
    c, client, src = _rewrite_run([
        {"index": None, "confidence": 0.0, "reason": "reading only"},
        {"queries": ["essential hypertension"]},
        {"index": 2, "confidence": 0.9, "reason": "same condition"},
    ])
    assert c.code == "I10" and c.needs_review is False
    assert client.calls == 3
    assert "rewrite:essential hypertension" in c.resolution_path
    assert "rewrite:new_candidates:1" in c.resolution_path
    # the second selection sees the merged, deduplicated list
    assert "1. R03.0" in client.prompts[2] and "2. I10" in client.prompts[2]
    assert src.validated == ["I10"]
    assert c.resolution_path[-1] == "accept"


def test_rewrite_after_low_confidence_pick():
    c, client, _ = _rewrite_run([
        {"index": 1, "confidence": 0.3, "reason": "unsure"},
        {"queries": ["essential hypertension"]},
        {"index": 2, "confidence": 0.85, "reason": "same condition"},
    ])
    assert c.code == "I10"
    assert any(p.startswith("reject:low_confidence") for p in c.resolution_path)
    assert client.calls == 3


def test_rewrite_runs_when_nothing_was_retrieved():
    results = {"essential hypertension": HTN_CANDS}
    c, client, _ = _rewrite_run([
        {"queries": ["essential hypertension"]},
        {"index": 1, "confidence": 0.9, "reason": "x"},
    ], results=results)
    assert c.code == "I10" and client.calls == 2


def test_rewrite_finds_nothing_abstains():
    c, client, src = _rewrite_run([
        {"index": None, "confidence": 0.0, "reason": "none fit"},
        {"queries": ["blood pressure disorder", "raised arterial pressure"]},
    ])
    assert c.code is None and c.needs_review is True
    assert "rewrite:new_candidates:0" in c.resolution_path
    assert c.resolution_path[-1] == "abstain"
    assert client.calls == 2  # no second selection without new candidates
    assert src.validated == []


def test_rewrite_low_confidence_kept_when_nothing_new():
    c, _, _ = _rewrite_run([
        {"index": 1, "confidence": 0.3, "reason": "unsure"},
        {"queries": []},
    ])
    assert c.code is None and c.confidence == 0.3
    assert "rewrite:none" in c.resolution_path


def test_rewrite_cannot_produce_code_outside_candidates():
    # The second selection names a code that was never retrieved: rejected.
    c, _, src = _rewrite_run([
        {"index": None, "confidence": 0.0, "reason": "x"},
        {"queries": ["essential hypertension"]},
        {"index": 2, "code": "I11.9", "confidence": 0.95, "reason": "x"},
    ])
    assert c.code is None
    assert any(p.startswith("reject:code_not_in_candidates") for p in c.resolution_path)
    assert src.validated == []
    # ... and an index past the merged list is rejected too
    c, _, _ = _rewrite_run([
        {"index": None, "confidence": 0.0, "reason": "x"},
        {"queries": ["essential hypertension"]},
        {"index": 3, "confidence": 0.95, "reason": "x"},
    ])
    assert c.code is None and "llm_select:index_out_of_range:3" in c.resolution_path


def test_rewrite_discards_code_like_phrases():
    c, _, src = _rewrite_run([
        {"index": None, "confidence": 0.0, "reason": "x"},
        {"queries": ["I10", "i10.9"]},
    ])
    assert c.code is None
    assert all(q.upper() not in {"I10", "I10.9"} for q in src.searches)
    assert any(p.startswith("rewrite:rejected_code_like") for p in c.resolution_path)


def test_rewrite_at_most_three_phrases_and_one_round():
    queries = ["a one", "b two", "c three", "d four"]
    results = {HBP: HBP_CANDS, **{q: [] for q in queries}}
    c, client, src = _rewrite_run([
        {"index": None, "confidence": 0.0, "reason": "x"},
        {"queries": queries},
    ], results=results, max_icd10_tool_calls_per_term=10)
    assert src.searches == [HBP, "a one", "b two", "c three"]
    rewrite_prompts = [p for p in client.prompts if "search phrases" in p]
    assert len(rewrite_prompts) == 1


def test_rewrite_respects_per_term_limit():
    # per-term budget 3: 1 initial retrieval + 1 rewrite retrieval, leaving one
    # call to validate the pick.
    c, _, src = _rewrite_run([
        {"index": None, "confidence": 0.0, "reason": "x"},
        {"queries": ["essential hypertension", "primary hypertension"]},
        {"index": 2, "confidence": 0.9, "reason": "x"},
    ], max_icd10_tool_calls_per_term=3)
    assert src.searches == [HBP, "essential hypertension"]
    assert "budget_exhausted" in c.resolution_path
    assert c.code == "I10" and src.validated == ["I10"]


def test_rewrite_respects_per_note_limit():
    c, _, src = _rewrite_run([
        {"index": None, "confidence": 0.0, "reason": "x"},
        {"queries": ["essential hypertension"]},
    ], max_icd10_tool_calls_per_note=2)
    assert src.searches == [HBP]  # no rewrite retrieval: only the validation call is left
    assert c.code is None and "budget_exhausted" in c.resolution_path


def test_rewrite_llm_error_abstains():
    class FailSecond(_Capture):
        def complete(self, system, user):
            if self.calls >= 1:
                self.calls += 1
                raise LLMError("down")
            return super().complete(system, user)

    src = _Source(HBP_RESULTS, HBP_VALID)
    client = FailSecond([{"index": None, "confidence": 0.0, "reason": "x"}])
    c = Icd10Coder(source=src, cfg=_rag_cfg(icd10_rewrite=True), client=client).resolve(
        HBP, Icd10Tools(src))
    assert c.code is None
    assert any(p.startswith("rewrite:llm_error") for p in c.resolution_path)


def test_rewrite_off_keeps_single_selection():
    src = _Source(HBP_RESULTS, HBP_VALID)
    client = _Capture([{"index": None, "confidence": 0.0, "reason": "x"},
                       {"queries": ["essential hypertension"]}])
    c = Icd10Coder(source=src, cfg=_rag_cfg(icd10_rewrite=False), client=client).resolve(
        HBP, Icd10Tools(src))
    assert c.code is None and client.calls == 1
    assert not any(p.startswith("rewrite") for p in c.resolution_path)


def test_rewrite_is_on_by_default():
    assert type(get_settings()).model_fields["icd10_rewrite"].default is True


# ---- eval: ICD-10 coding of the gold terms (python -m eval.evaluate icd10) ----

class _Checker:
    """Stands in for NLM's code lookup in the eval's independent validity check."""
    def __init__(self, known):
        self.known = known

    def _get(self, params):
        code = params["terms"].upper()
        return [1, [code], None, [[code, "x"]]] if code in self.known else [0, [], None, []]


def _icd_gold(tmp_path, rows):
    path = tmp_path / "icd.jsonl"
    lines = [{"_meta": {}}] + [{"id": f"ICD{i:02d}", "term": t, "gold_code": c, "official_description": ""}
                               for i, (t, c) in enumerate(rows, 1)]
    path.write_text("\n".join(json.dumps(l) for l in lines) + "\n", encoding="utf-8")
    return path


def test_icd10_eval_rag_counts_correct_wrong_abstained(tmp_path):
    from eval.evaluate import icd10_eval
    data = _icd_gold(tmp_path, [("hypertension", "I10"), ("asthma", "J45.20"), ("madeupitis", "X00")])
    client = ScriptedClient([{"index": 1, "confidence": 0.95, "reason": "match"}])
    r = icd10_eval("rag", "m", dataset=data, source=FakeIcd10Source(), client=client,
                   checker=_Checker({"I10", "J45.909"}), rewrite=False)
    assert (r["mode"], r["model"], r["terms"]) == ("rag", "m", 3)
    assert (r["rewrite"], r["rewrites"]) == (False, 0)
    assert (r["correct"], r["wrong"], r["abstained"], r["invalid"]) == (1, 1, 1, 0)
    assert client.calls == 2                      # no candidates for "madeupitis" -> no LLM call
    assert r["llm_errors"] == 0 and r["complete"] is True
    assert [t["outcome"] for t in r["per_term"]] == ["correct", "wrong", "abstained"]


def test_icd10_eval_deterministic_uses_no_llm_and_flags_invalid_codes(tmp_path):
    from eval.evaluate import icd10_eval
    data = _icd_gold(tmp_path, [("pneumonia", "J18.9"), ("type 2 diabetes", "E11.9")])
    r = icd10_eval("deterministic", "m", dataset=data, source=FakeIcd10Source(), checker=_Checker({"J18.9"}))
    assert (r["mode"], r["model"]) == ("deterministic", None)
    assert (r["correct"], r["invalid"]) == (2, 1)     # E11.9 not known to the checker -> invalid


class _FailingClient:
    def __init__(self, status):
        self.status = status

    def complete(self, system, user):
        raise LLMError(f"LLM HTTP {self.status}: x", status=self.status)


def test_icd10_eval_stops_on_429_and_counts_other_llm_errors(tmp_path):
    import pytest
    from eval.evaluate import RateLimitStop, icd10_eval
    data = _icd_gold(tmp_path, [("hypertension", "I10"), ("asthma", "J45.909")])
    with pytest.raises(RateLimitStop):
        icd10_eval("rag", "m", dataset=data, source=FakeIcd10Source(), client=_FailingClient(429),
                   checker=_Checker({"I10"}))
    r = icd10_eval("rag", "m", dataset=data, source=FakeIcd10Source(), client=_FailingClient(500),
                   checker=_Checker({"I10", "J45.909"}))
    assert r["llm_errors"] == 2 and r["complete"] is False   # string-matched instead: never hidden


def test_icd10_gold_set_is_15_distinct_maccrobat_diagnoses():
    from eval.evaluate import ICD10_GOLD, MACCROBAT_OUT, load
    rows = load(ICD10_GOLD)
    gold = {r["id"]: r["gold"] for r in load(MACCROBAT_OUT)}
    assert len(rows) == 15 and len({r["term"] for r in rows}) == 15
    assert all(r["term"] in gold[r["note"]]["diagnosis"] for r in rows)   # expert-tagged in that note
    assert all(r["gold_code"] and r["official_description"] for r in rows)
    assert {r["gold_code"]: r["official_description"] for r in rows}["Q21.10"] == "Atrial septal defect, unspecified"


def test_icd10_eval_rewrite_on_records_rewrites(tmp_path):
    from eval.evaluate import icd10_eval
    data = _icd_gold(tmp_path, [("hypertension", "I10"), ("madeupitis", "X00")])
    client = ScriptedClient([{"index": 1, "confidence": 0.95, "reason": "match"},
                             {"queries": ["made up disease"]}])
    r = icd10_eval("rag", "m", dataset=data, source=FakeIcd10Source(), client=client,
                   checker=_Checker({"I10"}), rewrite=True)
    assert (r["rewrite"], r["rewrites"]) == (True, 1)   # only the term with no candidates
    assert (r["correct"], r["abstained"]) == (1, 1)
    assert r["per_term"][1]["rewrite"] == "made up disease"


# ---- generic-code probe ----------------------------------------------------
# NLM names below are real NLM search results for "<term> unspecified" (2026-12-05).
from medextract.icd10.coder import generic_rank  # noqa: E402

PNEUMONIA_PROBE = [Candidate("J12.9", "Viral pneumonia, unspecified", 0.86),
                   Candidate("J15.9", "Unspecified bacterial pneumonia", 0.81),
                   Candidate("J18.9", "Pneumonia, unspecified organism", 0.81),
                   Candidate("P23.9", "Congenital pneumonia, unspecified", 0.78)]
DVT_PROBE = [Candidate("I82.402", "Acute embolism and thrombosis of unspecified deep veins of left lower extremity", 0.58),
             Candidate("I82.401", "Acute embolism and thrombosis of unspecified deep veins of right lower extremity", 0.57),
             Candidate("I82.409", "Acute embolism and thrombosis of unspecified deep veins of unspecified lower extremity", 0.54),
             Candidate("I82.499", "Acute embolism and thrombosis of other specified deep vein of unspecified lower extremity", 0.53)]
GASTRITIS_PROBE = [Candidate("K29.71", "Gastritis, unspecified, with bleeding", 0.9),
                   Candidate("K29.70", "Gastritis, unspecified, without bleeding", 0.9),
                   Candidate("K29.50", "Unspecified chronic gastritis without bleeding", 0.8)]


def _pick(term, cands):
    ranked = sorted((generic_rank(term, c.description), c.code) for c in cands
                    if generic_rank(term, c.description) is not None)
    return ranked[0][1] if ranked else None


def test_generic_rank_picks_the_plain_unspecified_code():
    assert _pick("pneumonia", PNEUMONIA_PROBE) == "J18.9"
    assert _pick("deep vein thrombosis", DVT_PROBE) == "I82.409"
    assert _pick("gastritis", GASTRITIS_PROBE) == "K29.70"
    assert _pick("heart failure", [Candidate("I50.810", "Right heart failure, unspecified", 0.9),
                                   Candidate("I50.9", "Heart failure, unspecified", 0.98)]) == "I50.9"


def test_generic_rank_needs_every_term_word_and_an_unspecified_mark():
    assert generic_rank("stroke", "Cerebral infarction, unspecified") is None
    assert generic_rank("pneumonia", "Lobar pneumonia") is None


def _probe_run(term, first, probe, llm, valid, **kw):
    src = _Source({term: first, f"{term} unspecified": probe}, valid)
    client = ScriptedClient(llm)
    cfg = _rag_cfg(icd10_generic_probe=True, **kw)
    return Icd10Coder(source=src, cfg=cfg, client=client).resolve(
        term, Icd10Tools(src), evidence=term), client, src


PNEU_FIRST = [Candidate("J18.1", "Lobar pneumonia, unspecified organism", 0.7),
              Candidate("J12.9", "Viral pneumonia, unspecified", 0.7)]


def test_probe_adds_generic_candidate_and_llm_can_pick_it():
    c, client, src = _probe_run("pneumonia", PNEU_FIRST, PNEUMONIA_PROBE,
                                [{"index": 3, "confidence": 0.9, "reason": "no organism stated"}],
                                {"J18.9", "J18.1", "J12.9"})
    assert src.searches == ["pneumonia", "pneumonia unspecified"]
    assert "generic_probe:added:J18.9" in c.resolution_path
    assert any(p.startswith("candidates:") and "3=J18.9" in p for p in c.resolution_path)
    assert c.code == "J18.9" and src.validated == ["J18.9"]


def test_probe_skips_code_already_retrieved():
    first = PNEU_FIRST + [Candidate("J18.9", "Pneumonia, unspecified organism", 0.6)]
    c, _, _ = _probe_run("pneumonia", first, PNEUMONIA_PROBE,
                         [{"index": 3, "confidence": 0.9, "reason": "x"}], {"J18.9"})
    assert "generic_probe:already:J18.9" in c.resolution_path


def test_probe_never_adds_a_non_matching_code():
    first = [Candidate("E11.65", "Type 2 diabetes mellitus with hyperglycemia", 1.0)]
    probe = [Candidate("E11.9", "Type 2 diabetes mellitus without complications", 0.8),
             Candidate("R73.9", "Hyperglycemia, unspecified", 0.7)]
    c, _, _ = _probe_run(TERM, first, probe, [{"index": 1, "confidence": 0.95, "reason": "x"}],
                         {"E11.65"})
    assert "generic_probe:none" in c.resolution_path and c.code == "E11.65"


def test_probe_not_run_when_term_says_unspecified_or_switched_off():
    term = "pneumonia, unspecified"
    src = _Source({term: PNEU_FIRST}, {"J18.1"})
    Icd10Coder(source=src, cfg=_rag_cfg(icd10_generic_probe=True),
               client=ScriptedClient([{"index": 1, "confidence": 0.9, "reason": "x"}])
               ).resolve(term, Icd10Tools(src), evidence=term)
    assert all("unspecified unspecified" not in q for q in src.searches)
    c, _, src = _probe_run("pneumonia", PNEU_FIRST, PNEUMONIA_PROBE,
                           [{"index": 1, "confidence": 0.9, "reason": "x"}], {"J18.1"})
    assert len(src.searches) == 2
    src = _Source({"pneumonia": PNEU_FIRST, "pneumonia unspecified": PNEUMONIA_PROBE}, {"J18.1"})
    Icd10Coder(source=src, cfg=_rag_cfg(),
               client=ScriptedClient([{"index": 1, "confidence": 0.9, "reason": "x"}])
               ).resolve("pneumonia", Icd10Tools(src), evidence="pneumonia")
    assert src.searches == ["pneumonia"]


def test_probe_keeps_a_call_in_reserve_for_validation():
    c, _, src = _probe_run("pneumonia", PNEU_FIRST, PNEUMONIA_PROBE,
                           [{"index": 1, "confidence": 0.9, "reason": "x"}], {"J18.1"},
                           max_icd10_tool_calls_per_term=2)
    assert src.searches == ["pneumonia"] and src.validated == ["J18.1"]


def test_generic_probe_is_on_by_default():
    assert type(get_settings()).model_fields["icd10_generic_probe"].default is True
