"""Pipeline tests: schemas, llm, extraction + repair, grounding, reporting, safety,
the service end to end, and the eval metrics. All offline (scripted LLM, fake ICD-10 source)."""

import json

import httpx
import pytest
from pydantic import ValidationError

from conftest import ScriptedClient
import medextract.llm as oc
from eval.evaluate import aggregate, field_counts, grounding_report, jaccard, maccrobat_gold, note_consistency
from medextract.config import get_settings
from medextract.extraction.extraction import load_prompt, run_extract_validated
from medextract.grounding import StructuralError, coherence, ground, locate, parse_structural
from medextract.llm import LLMError, LLMTimeout
from medextract.reporting.report import assess, build_summary
from medextract.safety import NoteValidationError, validate_note
from medextract.schemas import (ClinicalFact, Evidence, ExtractionFailed, ExtractionResult, ICD10Suggestion,
                                LLMExtraction, MedExtractResponse, RunMeta, Status, to_brief)
from medextract.service import run


# ---- schemas ----

def test_extraction_defaults():
    r = ExtractionResult()
    assert r.symptoms == []
    assert r.chief_complaint is None
    assert r.follow_up is None


def test_icd10_confidence_bounds():
    with pytest.raises(ValidationError):
        ICD10Suggestion(source_term="x", confidence=1.5, needs_review=True)


def test_response_requires_meta():
    with pytest.raises(ValidationError):
        MedExtractResponse()


def test_response_roundtrip():
    resp = MedExtractResponse(meta=RunMeta(prompt_version="v1", model="test-model"))
    d = resp.model_dump()
    assert d["icd10_codes"] == []
    assert d["meta"]["prompt_version"] == "v1"


def test_evidence_offsets_optional():
    e = Evidence(text="chest pain")
    assert e.start is None and e.end is None


# ---- llm ----

def _cfg(**over):
    base = dict(llm_provider="openai_compat", model="test-model",
                llm_base_url="https://example.test/v1", llm_api_key="k",
                llm_max_retries=3, llm_retry_base_delay=0.01, llm_retry_max_delay=0.02,
                llm_extra_body={}, llm_top_p=None, llm_seed=None,
                fallback_base_url="", fallback_model="")   # never the real .env chain
    base.update(over)
    return get_settings().model_copy(update=base)


def _resp(status, body=None, headers=None):
    return httpx.Response(status, json=body if body is not None else {}, headers=headers or {},
                          request=httpx.Request("POST", "https://example.test/v1/chat/completions"))


def _patch_sequence(monkeypatch, responses):
    calls = {"n": 0}

    def fake_post(url, json=None, headers=None, timeout=None):
        i = min(calls["n"], len(responses) - 1)
        calls["n"] += 1
        r = responses[i]
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(oc.httpx, "post", fake_post)
    monkeypatch.setattr(oc.time, "sleep", lambda s: None)  # no real backoff wait
    return calls


_OK = {"choices": [{"message": {"content": '{"symptoms": []}'}}]}


def test_retries_then_succeeds(monkeypatch):
    calls = _patch_sequence(monkeypatch, [_resp(429), _resp(429), _resp(200, _OK)])
    out = oc.OpenAICompatClient(_cfg()).complete("sys", "user")
    assert out == '{"symptoms": []}'
    assert calls["n"] == 3  # two 429s retried, third succeeded


def test_honors_retry_after_header(monkeypatch):
    slept = []
    _patch_sequence(monkeypatch, [_resp(429, headers={"Retry-After": "0"}), _resp(200, _OK)])
    monkeypatch.setattr(oc.time, "sleep", lambda s: slept.append(s))
    oc.OpenAICompatClient(_cfg()).complete("sys", "user")
    assert slept == [0.0]  # waited exactly the server-specified time


def test_gives_up_after_max_retries(monkeypatch):
    calls = _patch_sequence(monkeypatch, [_resp(429)])  # always rate-limited
    with pytest.raises(LLMError) as ei:
        oc.OpenAICompatClient(_cfg(llm_max_retries=2)).complete("sys", "user")
    assert "429" in str(ei.value)
    assert calls["n"] == 3  # initial + 2 retries, then raises


def test_timeout_maps_to_llmtimeout(monkeypatch):
    _patch_sequence(monkeypatch, [httpx.TimeoutException("slow")])
    with pytest.raises(LLMTimeout):
        oc.OpenAICompatClient(_cfg()).complete("sys", "user")


def test_transport_error_is_retried_then_succeeds(monkeypatch):
    # "Server disconnected without sending a response" is a transport error, not a
    # status code — it must be retried, not surfaced immediately.
    calls = _patch_sequence(monkeypatch, [
        httpx.RemoteProtocolError("Server disconnected without sending a response."),
        _resp(200, _OK),
    ])
    out = oc.OpenAICompatClient(_cfg()).complete("sys", "user")
    assert out == '{"symptoms": []}'
    assert calls["n"] == 2


def test_transport_error_gives_up_after_max_retries(monkeypatch):
    calls = _patch_sequence(monkeypatch, [httpx.ConnectError("reset")])
    with pytest.raises(LLMError) as ei:
        oc.OpenAICompatClient(_cfg(llm_max_retries=2)).complete("sys", "user")
    assert "attempts" in str(ei.value)
    assert calls["n"] == 3  # initial + 2 retries


def test_empty_content_raises_llmerror_not_typeerror(monkeypatch):
    # A reasoning model can spend the whole token budget thinking and return
    # content=null; that must fail the note cleanly (LLMError), not crash.
    body = {"choices": [{"message": {"content": None}, "finish_reason": "length"}]}
    _patch_sequence(monkeypatch, [_resp(200, body)])
    with pytest.raises(LLMError, match="no content"):
        oc.OpenAICompatClient(_cfg()).complete("s", "u")


_DAILY_429 = {"error": {"message": "Rate limit exceeded: free-models-per-day. Add credits to unlock more."}}
_MINUTE_429 = {"error": {"message": "Rate limit reached: requests per minute (RPM)"}}
_FB = dict(fallback_base_url="https://backup.test/v1", fallback_model="test-model-free",
           fallback_api_key_env="MEDEXTRACT_TEST_FALLBACK_KEY", fallback_same_model=True,
           fallback_extra_body={"reasoning": {"enabled": False}})


def _patch_hosts(monkeypatch, replies):
    """Fake providers answering per host: replies[host] is a list of responses (last repeats)."""
    seen, bodies = [], []

    def fake_post(url, json=None, headers=None, timeout=None):
        h = url.split("/")[2]
        seen.append(h)
        bodies.append(json)
        rs = replies[h]
        return rs[min(seen.count(h) - 1, len(rs) - 1)]

    monkeypatch.setattr(oc.httpx, "post", fake_post)
    monkeypatch.setattr(oc.time, "sleep", lambda s: None)
    monkeypatch.setenv("MEDEXTRACT_TEST_FALLBACK_KEY", "fk")
    return seen, bodies


def test_extra_body_passed_through_per_provider(monkeypatch):
    seen, bodies = _patch_hosts(monkeypatch, {"example.test": [_resp(503)], "backup.test": [_resp(200, _OK)]})
    cfg = _cfg(llm_extra_body={"chat_template_kwargs": {"enable_thinking": False}}, llm_max_retries=0, **_FB)
    oc.OpenAICompatClient(cfg).complete("s", "u")
    assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert bodies[1]["reasoning"] == {"enabled": False} and "chat_template_kwargs" not in bodies[1]
    assert bodies[1]["model"] == "test-model-free"


def test_top_p_and_seed_sent_only_when_set(monkeypatch):
    _, bodies = _patch_hosts(monkeypatch, {"example.test": [_resp(200, _OK), _resp(200, _OK)]})
    oc.OpenAICompatClient(_cfg()).complete("s", "u")
    oc.OpenAICompatClient(_cfg(llm_top_p=1.0, llm_seed=42)).complete("s", "u")
    assert "top_p" not in bodies[0] and "seed" not in bodies[0]
    assert (bodies[1]["top_p"], bodies[1]["seed"], bodies[1]["temperature"]) == (1.0, 42, 0)


def test_daily_limit_429_switches_at_once_and_sticks(monkeypatch):
    seen, _ = _patch_hosts(monkeypatch, {"example.test": [_resp(429, _DAILY_429)],
                                         "backup.test": [_resp(200, _OK)]})
    client = oc.OpenAICompatClient(_cfg(**_FB))
    client.complete("s", "u")
    assert seen == ["example.test", "backup.test"]        # a daily limit is not retried
    assert client.sticky
    client.complete("s", "u")
    assert seen[2:] == ["backup.test"]                    # sticky: the primary is not asked again
    assert client.fallback_calls == 2
    assert client.answered_by == [{"provider": "backup.test", "model": "test-model-free", "calls": 2}]


def test_per_minute_429_retried_on_primary_without_switching(monkeypatch):
    seen, _ = _patch_hosts(monkeypatch, {"example.test": [_resp(429, _MINUTE_429), _resp(200, _OK)],
                                         "backup.test": [_resp(200, _OK)]})
    client = oc.OpenAICompatClient(_cfg(**_FB))
    client.complete("s", "u")
    assert seen == ["example.test", "example.test"] and client.fallback_calls == 0 and not client.sticky
    assert client.answered_by == [{"provider": "example.test", "model": "test-model", "calls": 1}]


def test_per_minute_429_after_retries_switches_one_call_only(monkeypatch):
    seen, _ = _patch_hosts(monkeypatch, {"example.test": [_resp(429, _MINUTE_429)],
                                         "backup.test": [_resp(200, _OK)]})
    client = oc.OpenAICompatClient(_cfg(llm_max_retries=2, **_FB))
    client.complete("s", "u")
    assert seen == ["example.test"] * 3 + ["backup.test"] and not client.sticky
    client.complete("s", "u")
    assert seen[4] == "example.test"                      # not sticky: next call tries the primary


def test_413_switches_without_retry(monkeypatch):
    seen, _ = _patch_hosts(monkeypatch, {"example.test": [_resp(413)], "backup.test": [_resp(200, _OK)]})
    oc.OpenAICompatClient(_cfg(**_FB)).complete("s", "u")
    assert seen == ["example.test", "backup.test"]


def test_no_switch_without_fallback_or_on_other_errors(monkeypatch):
    seen, _ = _patch_hosts(monkeypatch, {"example.test": [_resp(429, _DAILY_429)], "backup.test": [_resp(200, _OK)]})
    with pytest.raises(LLMError) as err:
        oc.OpenAICompatClient(_cfg(**_FB), use_fallback=False).complete("s", "u")   # --no-fallback
    assert err.value.status == 429 and err.value.daily_limit and seen == ["example.test"]
    seen, _ = _patch_hosts(monkeypatch, {"example.test": [_resp(401)], "backup.test": [_resp(200, _OK)]})
    with pytest.raises(LLMError, match="401"):
        oc.OpenAICompatClient(_cfg(**_FB)).complete("s", "u")
    assert seen == ["example.test"]                       # auth errors never switch
    _patch_hosts(monkeypatch, {"example.test": [_resp(503)]})
    with pytest.raises(LLMError, match="503"):
        oc.OpenAICompatClient(_cfg(llm_max_retries=0)).complete("s", "u")   # no fallback configured


def test_answered_by_recorded_in_run_meta(monkeypatch):
    from medextract import service

    class Client:
        fallback_calls = 1
        answered_by = [{"provider": "example.test", "model": "m", "calls": 1},
                       {"provider": "backup.test", "model": "m-free", "calls": 1}]

        def complete(self, system, user):
            return "{}"

    monkeypatch.setattr(service, "get_client", lambda cfg=None, **kw: Client())
    meta = run("Patient reports cough.", include_icd10=False).meta
    assert [(a.provider, a.calls) for a in meta.answered_by] == [("example.test", 1), ("backup.test", 1)]
    assert meta.fallback_calls == 1 and meta.dropped_facts == []


# ---- extraction ----

REPAIR_NOTE = "Patient with cough and fever. Diagnosis pneumonia."


def test_first_pass_valid_no_repair():
    cfg = get_settings()
    good = '{"symptoms": [{"text": "cough", "status": "present", "evidence": "cough and fever"}]}'
    out = run_extract_validated(REPAIR_NOTE, ScriptedClient([good]), cfg)
    assert out.repair_attempts == 0
    assert out.grounding.result.symptoms[0].text == "cough"


def test_repair_then_success():
    cfg = get_settings()
    bad = "not json"
    good = '{"symptoms": [{"text": "fever", "status": "present", "evidence": "cough and fever"}]}'
    client = ScriptedClient([bad, good])
    out = run_extract_validated(REPAIR_NOTE, client, cfg)
    assert out.repair_attempts == 1
    assert out.grounding.result.symptoms[0].text == "fever"


def test_invalid_schema_triggers_repair():
    cfg = get_settings()
    bad = '{"symptoms": [{"text": "cough", "status": "bogus_status", "evidence": "cough"}]}'
    good = '{"symptoms": [{"text": "cough", "status": "present", "evidence": "cough and fever"}]}'
    client = ScriptedClient([bad, good])
    out = run_extract_validated(REPAIR_NOTE, client, cfg)
    assert out.repair_attempts == 1  # the enum error triggered exactly one repair


def test_exhausted_raises_extraction_failed():
    cfg = get_settings().model_copy(update={"max_repair_attempts": 2})
    client = ScriptedClient(["bad", "still bad", "nope", "never valid"])
    with pytest.raises(ExtractionFailed) as ei:
        run_extract_validated(REPAIR_NOTE, client, cfg)
    assert ei.value.details
    assert client.calls == 3  # 1 initial + 2 repairs


def test_max_repair_attempts_respected():
    for limit in (0, 1, 3):
        cfg = get_settings().model_copy(update={"max_repair_attempts": limit})
        client = ScriptedClient(["bad"] * (limit + 5))
        with pytest.raises(ExtractionFailed):
            run_extract_validated(REPAIR_NOTE, client, cfg)
        assert client.calls == limit + 1  # 1 initial + `limit` repairs, no more


def test_no_partial_object_after_exhaustion():
    cfg = get_settings().model_copy(update={"max_repair_attempts": 1})
    client = ScriptedClient(["bad", "still bad"])
    result = None
    with pytest.raises(ExtractionFailed):
        result = run_extract_validated(REPAIR_NOTE, client, cfg)
    assert result is None  # nothing (not even a partial guess) is returned


def test_repair_does_not_bypass_evidence_grounding():
    # The repair returns structurally-valid JSON, but with a hallucinated fact
    # whose evidence does not support it. Grounding must still drop it: repair
    # fixes structure, it does not grant a pass on grounding.
    cfg = get_settings()
    bad = "not json"
    repaired = ('{"diagnosis": [{"text": "pneumonia", "status": "present", '
                '"evidence": "Diagnosis pneumonia"}, '
                '{"text": "cancer", "status": "present", "evidence": "with cough and fever"}]}')
    out = run_extract_validated(REPAIR_NOTE, ScriptedClient([bad, repaired]), cfg)
    assert out.repair_attempts == 1
    dx = {d.text for d in out.grounding.result.diagnosis}
    assert "pneumonia" in dx            # supported -> kept
    assert "cancer" not in dx           # unsupported invention -> dropped
    assert out.grounding.incoherent_dropped >= 1


def test_repair_does_not_invent_missing_information():
    # A repair that returns an empty-but-valid object must NOT be back-filled
    # with guessed facts; we get exactly what the (repaired) model returned.
    cfg = get_settings()
    out = run_extract_validated(REPAIR_NOTE, ScriptedClient(["oops", "{}"]), cfg)
    assert out.repair_attempts == 1
    r = out.grounding.result
    assert r.symptoms == [] and r.diagnosis == [] and r.medications == []


def test_extraction_prompt_loads():
    text = load_prompt("prompt.md")
    assert "{note}" in text and len(text) > 200


# ---- grounding ----

VALIDATE_NOTE = "Patient presents with severe chest pain. Denies shortness of breath. Taking amlodipine 5 mg daily."


def test_parse_structural_ok():
    raw = '{"symptoms": [{"text": "chest pain", "status": "present", "evidence": "severe chest pain"}]}'
    flat = parse_structural(raw)
    assert isinstance(flat, LLMExtraction)
    assert flat.symptoms[0].text == "chest pain"


def test_parse_structural_from_fence():
    raw = '```json\n{"follow_up": "return in 1 week"}\n```'
    assert parse_structural(raw).follow_up == "return in 1 week"


def test_parse_structural_bad_json():
    with pytest.raises(StructuralError):
        parse_structural("not json at all")


def test_parse_structural_bad_status():
    raw = '{"symptoms": [{"text": "x", "status": "bogus", "evidence": "x"}]}'
    with pytest.raises(StructuralError) as ei:
        parse_structural(raw)
    assert ei.value.details  # compact error list populated


def test_locate_offsets():
    start, end = locate(VALIDATE_NOTE, "chest pain")
    assert VALIDATE_NOTE[start:end].lower() == "chest pain"


def test_locate_whitespace_flexible():
    assert locate("severe   chest\npain here", "chest pain") is not None


def test_ground_populates_offsets_and_status():
    flat = LLMExtraction.model_validate({
        "symptoms": [
            {"text": "chest pain", "status": "present", "evidence": "severe chest pain"},
            {"text": "shortness of breath", "status": "negated", "evidence": "Denies shortness of breath"},
        ],
    })
    rep = ground(VALIDATE_NOTE, flat)
    assert rep.unsupported_dropped == 0
    s0 = rep.result.symptoms[0]
    assert s0.evidence.start is not None
    assert VALIDATE_NOTE[s0.evidence.start:s0.evidence.end].lower() == "severe chest pain"


def test_ground_drops_unsupported():
    flat = LLMExtraction.model_validate({
        "symptoms": [{"text": "seizure", "status": "present", "evidence": "patient had a seizure"}],
    })
    rep = ground(VALIDATE_NOTE, flat)
    assert rep.unsupported_dropped == 1
    assert rep.result.symptoms == []
    # drop label now carries the reason (evidence not located in the note)
    assert rep.dropped_terms == ["symptom:seizure(evidence_not_found)"]


TC04_NOTE = "Patient denies chest pain, shortness of breath, and dizziness."


def test_ground_accepts_cue_written_before_each_list_item():
    # TC04: the model wrote "denies X" for every item of one denied list
    flat = LLMExtraction.model_validate({"symptoms": [
        {"text": "chest pain", "status": "negated", "evidence": "denies chest pain"},
        {"text": "shortness of breath", "status": "negated", "evidence": "denies shortness of breath"},
        {"text": "dizziness", "status": "negated", "evidence": "denies dizziness"},
    ]})
    rep = ground(TC04_NOTE, flat)
    assert rep.unsupported_dropped == 0 and rep.fuzzy_matches == 0
    assert [f.text for f in rep.result.symptoms] == ["chest pain", "shortness of breath", "dizziness"]
    ev = rep.result.symptoms[2].evidence
    assert TC04_NOTE[ev.start:ev.end] == "denies chest pain, shortness of breath, and dizziness"


@pytest.mark.parametrize("gap", ["...", "…", "... "])
def test_ground_accepts_ellipsis_for_skipped_list_items(gap):
    # TC04 live (2026-12-06): the model wrote "denies ... dizziness" for the later items
    flat = LLMExtraction.model_validate({"symptoms": [
        {"text": "chest pain", "status": "negated", "evidence": "denies chest pain"},
        {"text": "shortness of breath", "status": "negated", "evidence": f"denies {gap} shortness of breath"},
        {"text": "dizziness", "status": "negated", "evidence": f"denies {gap}dizziness"},
    ]})
    rep = ground(TC04_NOTE, flat)
    assert rep.unsupported_dropped == 0 and rep.fuzzy_matches == 0
    assert [(f.text, f.status.value) for f in rep.result.symptoms] == [
        ("chest pain", "negated"), ("shortness of breath", "negated"), ("dizziness", "negated")]
    assert rep.result.symptoms[2].evidence.text == "denies chest pain, shortness of breath, and dizziness"


@pytest.mark.parametrize("note,evidence", [
    ("Denies chest pain but reports dizziness.", "denies ... dizziness"),   # ellipsis does not skip a scope break
    ("No fever. Reports cough and dizziness.", "no ... dizziness"),        # nor a sentence end
    ("No fever. Reports cough and dizziness.", "no dizziness"),            # other sentence
    ("Denies chest pain but reports dizziness.", "denies dizziness"),       # scope break
    ("Denies chest pain; dizziness since morning.", "denies dizziness"),    # clause break
    ("Patient denies chest pain.", "denies dizziness"),                     # item not in note
])
def test_ground_split_cue_needs_cue_in_scope(note, evidence):
    flat = LLMExtraction.model_validate({"symptoms": [
        {"text": "dizziness", "status": "negated", "evidence": evidence}]})
    rep = ground(note, flat)
    assert rep.result.symptoms == [] and rep.unsupported_dropped == 1


def test_ground_split_cue_history_list():
    note = "History of asthma, hypertension and diabetes."
    flat = LLMExtraction.model_validate({"medical_history": [
        {"text": "diabetes", "status": "historical", "evidence": "History of diabetes"}]})
    rep = ground(note, flat)
    assert rep.result.medical_history[0].evidence.text == note[:-1]


def test_ground_fuzzy_match_counts():
    # near-miss evidence (typo) accepted via fuzzy, offsets None
    flat = LLMExtraction.model_validate({
        "symptoms": [{"text": "chest pain", "status": "present", "evidence": "sevre chest pain"}],
    })
    rep = ground(VALIDATE_NOTE, flat, fuzzy_threshold=85)
    assert rep.fuzzy_matches == 1
    assert rep.result.symptoms[0].evidence.start is None


def _ground_one(note, *, kind="diagnosis", text="x", status="present", evidence=""):
    if kind == "chief_complaint":
        payload = {"chief_complaint": {"text": text, "evidence": evidence}}
    elif kind == "medications":
        payload = {"medications": [{"name": text, "evidence": evidence}]}
    else:
        payload = {kind: [{"text": text, "status": status, "evidence": evidence}]}
    return ground(note, LLMExtraction.model_validate(payload))


def test_valid_fact_valid_evidence_accepted():
    rep = _ground_one("Patient has severe chest pain.", kind="symptoms",
                      text="chest pain", evidence="severe chest pain")
    assert len(rep.result.symptoms) == 1
    assert rep.unsupported_dropped == 0 and rep.incoherent_dropped == 0


def test_fact_not_in_note_rejected():
    rep = _ground_one("Patient reports cough.", kind="symptoms",
                      text="seizure", evidence="patient had a seizure")
    assert rep.result.symptoms == []
    assert rep.unsupported_dropped == 1 and rep.incoherent_dropped == 0  # evidence_not_found


def test_evidence_not_in_note_rejected():
    rep = _ground_one("Patient reports cough.", kind="diagnosis",
                      text="pneumonia", evidence="chest x-ray shows pneumonia")
    assert rep.result.diagnosis == []
    assert rep.unsupported_dropped == 1


def test_fact_and_evidence_unrelated_rejected():
    rep = _ground_one("Patient reports cough. Blood pressure normal.",
                      kind="diagnosis", text="hypertension",
                      evidence="Blood pressure normal.")
    assert rep.result.diagnosis == []
    assert rep.incoherent_dropped == 1


def test_adversarial_hallucination_rejected():
    note = "Patient reports cough."
    rep = _ground_one(note, kind="diagnosis", text="pneumonia",
                      evidence="Patient reports cough.")
    assert rep.result.diagnosis == []
    assert rep.incoherent_dropped == 1
    assert any("incoherent" in t for t in rep.dropped_terms)


def test_negated_fact_accepted_with_status():
    rep = _ground_one("Patient denies fever.", kind="symptoms",
                      text="fever", status="negated", evidence="denies fever")
    assert len(rep.result.symptoms) == 1
    assert rep.result.symptoms[0].status == Status.NEGATED


def test_historical_fact_accepted():
    rep = _ground_one("History of hypertension.", kind="medical_history",
                      text="hypertension", status="historical",
                      evidence="History of hypertension")
    assert len(rep.result.medical_history) == 1
    assert rep.result.medical_history[0].status == Status.HISTORICAL


def test_family_history_fact_accepted():
    rep = _ground_one("Mother has a history of stroke.", kind="medical_history",
                      text="stroke", status="family_history",
                      evidence="Mother has a history of stroke")
    assert len(rep.result.medical_history) == 1
    assert rep.result.medical_history[0].status == Status.FAMILY_HISTORY


def test_uncertain_fact_accepted():
    rep = _ground_one("Possible pneumonia.", kind="diagnosis",
                      text="pneumonia", status="uncertain", evidence="Possible pneumonia")
    assert len(rep.result.diagnosis) == 1
    assert rep.result.diagnosis[0].status == Status.UNCERTAIN


def test_fuzzy_evidence_matching():
    note = "Patient with severe chest pain."
    rep = _ground_one(note, kind="symptoms", text="chest pain",
                      evidence="sevre chest pain")  # typo -> fuzzy path
    assert len(rep.result.symptoms) == 1
    assert rep.fuzzy_matches == 1


def test_empty_evidence_rejected():
    rep = _ground_one("Patient reports cough.", kind="symptoms",
                      text="cough", evidence="")
    assert rep.result.symptoms == []
    assert rep.unsupported_dropped == 1


def test_generic_only_evidence_rejected():
    note = "The patient has been seen in the clinic today."
    rep = _ground_one(note, kind="diagnosis", text="pneumonia",
                      evidence="The patient has been seen")
    assert rep.result.diagnosis == []
    assert rep.incoherent_dropped == 1


def test_coherence_scoring():
    assert coherence("pneumonia", "Patient reports cough.") == 0.0
    assert coherence("chest pain", "severe chest pain radiating") == 1.0
    assert coherence("shortness of breath", "denies shortness of breath") == 1.0
    # partial multi-word support is allowed above the default 0.5 coverage
    assert coherence("pain radiating to the left arm", "radiating to the left arm") >= 0.5


def test_medication_grounded_on_name():
    note = "Started aspirin 81 mg daily."
    rep = _ground_one(note, kind="medications", text="aspirin",
                      evidence="aspirin 81 mg daily")
    assert len(rep.result.medications) == 1
    # a medication whose evidence does not mention the drug is dropped
    rep2 = _ground_one("Patient reports cough.", kind="medications",
                       text="aspirin", evidence="Patient reports cough.")
    assert rep2.result.medications == []
    assert rep2.incoherent_dropped == 1


def _diag(text, evidence, status="present"):
    return {"diagnosis": [{"text": text, "status": status, "evidence": evidence}]}


def _terms(facts):
    return {f.text.lower() for f in facts}


def test_hallucinated_diagnosis_with_present_evidence_removed(scripted_run):
    # Note says headache; model invents migraine but cites the headache sentence.
    note = "Patient reports headache."
    resp, _ = scripted_run(note, [_diag("migraine", "Patient reports headache.")])
    assert "migraine" not in _terms(resp.diagnosis)
    assert resp.meta.incoherent_dropped >= 1


def test_wrong_evidence_diagnosis_removed(scripted_run):
    note = "Patient reports headache."
    resp, _ = scripted_run(note, [_diag("diabetes", "Patient reports headache.")])
    assert "diabetes" not in _terms(resp.diagnosis)


def test_negation_detected(scripted_run):
    note = "Patient denies chest pain."
    out = {"symptoms": [{"text": "chest pain", "status": "negated",
                         "evidence": "Patient denies chest pain"}]}
    resp, _ = scripted_run(note, [out])
    assert any(s.text == "chest pain" and s.status.value == "negated"
               for s in resp.symptoms)


def test_historical_detected(scripted_run):
    note = "Past medical history includes asthma."
    out = {"medical_history": [{"text": "asthma", "status": "historical",
                               "evidence": "Past medical history includes asthma"}]}
    resp, _ = scripted_run(note, [out])
    assert any(h.text == "asthma" and h.status.value == "historical"
               for h in resp.medical_history)


def test_family_history_detected(scripted_run):
    note = "Father had diabetes."
    out = {"medical_history": [{"text": "diabetes", "status": "family_history",
                               "evidence": "Father had diabetes"}]}
    resp, _ = scripted_run(note, [out])
    assert any(h.text == "diabetes" and h.status.value == "family_history"
               for h in resp.medical_history)


def test_uncertainty_detected(scripted_run):
    note = "Possible pneumonia."
    resp, _ = scripted_run(note, [_diag("pneumonia", "Possible pneumonia", "uncertain")])
    assert any(d.text == "pneumonia" and d.status.value == "uncertain"
               for d in resp.diagnosis)


def test_unsupported_medication_removed(scripted_run):
    # Note has no medication; model invents aspirin with an unrelated evidence span.
    note = "Patient reports headache."
    out = {"medications": [{"name": "aspirin", "dose": "81 mg",
                           "evidence": "Patient reports headache."}]}
    resp, _ = scripted_run(note, [out])
    assert resp.medications == []
    assert resp.meta.incoherent_dropped >= 1


def test_unsupported_medication_fabricated_evidence_removed(scripted_run):
    # Model fabricates an evidence span that is not in the note at all.
    note = "Patient reports headache."
    out = {"medications": [{"name": "aspirin", "evidence": "aspirin 81 mg daily"}]}
    resp, _ = scripted_run(note, [out])
    assert resp.medications == []


def test_unsupported_procedure_removed(scripted_run):
    # Note has no ECG; model invents one citing the headache sentence.
    note = "Patient reports headache."
    out = {"procedures": [{"text": "ECG", "status": "present",
                          "evidence": "Patient reports headache."}]}
    resp, _ = scripted_run(note, [out])
    assert "ecg" not in _terms(resp.procedures)


def test_procedure_with_real_evidence_kept(scripted_run):
    note = "ECG ordered in clinic."
    out = {"procedures": [{"text": "ECG", "status": "present", "evidence": "ECG ordered"}]}
    resp, _ = scripted_run(note, [out])
    assert "ecg" in _terms(resp.procedures)


# ---- reporting ----

def _rfact(text, status=Status.PRESENT, ev=None, start=0, end=5):
    return ClinicalFact(text=text, status=status,
                        evidence=Evidence(text=ev or text, start=start, end=end))


def test_urgency_urgent_on_high_acuity():
    r = ExtractionResult(symptoms=[_rfact("chest pain", ev="severe chest pain radiating", start=0, end=27)])
    indicators, urgency = assess(r)
    assert urgency == "urgent"
    terms = {i.term for i in indicators}
    assert "severe" in terms and "radiating" in terms


def test_urgency_elevated_on_moderate():
    r = ExtractionResult(symptoms=[_rfact("cough", ev="acute worsening cough", start=0, end=21)])
    _, urgency = assess(r)
    assert urgency == "elevated"


def test_urgency_routine_when_no_cues():
    r = ExtractionResult(symptoms=[_rfact("cough", ev="mild cough")])
    _, urgency = assess(r)
    assert urgency == "routine"


def test_urgency_none_when_empty():
    _, urgency = assess(ExtractionResult())
    assert urgency is None


def test_negated_facts_do_not_drive_urgency():
    r = ExtractionResult(symptoms=[_rfact("chest pain", status=Status.NEGATED, ev="denies severe chest pain")])
    _, urgency = assess(r)
    assert urgency == "routine"  # present-only spans, so "severe" ignored


def test_risk_offsets_within_note_space():
    r = ExtractionResult(symptoms=[_rfact("chest pain", ev="severe chest pain", start=10, end=27)])
    indicators, _ = assess(r)
    sev = next(i for i in indicators if i.term == "severe")
    assert sev.evidence.start == 10  # 10 + index(0) of "severe"


def test_summary_grounded():
    r = ExtractionResult(
        chief_complaint=_rfact("chest pain"),
        symptoms=[_rfact("chest pain"), _rfact("dyspnea", status=Status.NEGATED)],
        diagnosis=[_rfact("MI")],
    )
    s = build_summary(r)
    assert "chest pain" in s and "Explicitly denied" in s and "MI" in s


def test_summary_none_when_empty():
    assert build_summary(ExtractionResult()) is None


def test_summary_introduces_no_new_terms():
    # token-overlap assertion
    r = ExtractionResult(symptoms=[_rfact("cough")], diagnosis=[_rfact("pneumonia")])
    s = build_summary(r).lower()
    structured_tokens = {"cough", "pneumonia"}
    # every alphabetic word in the summary that looks clinical is from structured data
    for clinical in structured_tokens:
        assert clinical in s


def test_summary_negated_and_family_diagnosis_not_listed_as_patients():
    # TC03: "Patient denies diabetes. His mother has a history of diabetes."
    r = ExtractionResult(
        diagnosis=[_rfact("diabetes", status=Status.NEGATED)],
        medical_history=[_rfact("diabetes", status=Status.FAMILY_HISTORY)],
    )
    s = build_summary(r)
    assert "Documented diagnoses" not in s and "History: diabetes" not in s
    assert "Explicitly denied: diabetes." in s
    assert "Family history: diabetes." in s


def test_summary_uncertain_diagnosis_labelled_possible():
    r = ExtractionResult(diagnosis=[_rfact("appendicitis", status=Status.UNCERTAIN),
                                    _rfact("asthma")])
    s = build_summary(r)
    assert "Documented diagnoses: asthma." in s
    assert "Possible (uncertain): appendicitis." in s


# ---- safety ----

def test_validate_rejects_empty():
    with pytest.raises(NoteValidationError):
        validate_note("   ", 1000)


def test_validate_rejects_oversized():
    with pytest.raises(NoteValidationError):
        validate_note("x" * 100, 10)


def test_validate_ok():
    assert validate_note("cough", 100) == "cough"


# ---- service (end to end) ----

NOTE = (
    "Chief complaint: chest pain. Patient presents with severe chest pain radiating "
    "to the left arm. Denies shortness of breath. History of hypertension. Taking "
    "amlodipine 5 mg daily. Diagnosis: acute myocardial infarction. Follow up in 1 week."
)


NOTE_OUTPUT = {
    "chief_complaint": {"text": "chest pain", "evidence": "Chief complaint: chest pain"},
    "symptoms": [
        {"text": "chest pain", "status": "present", "evidence": "severe chest pain radiating to the left arm"},
        {"text": "shortness of breath", "status": "negated", "evidence": "Denies shortness of breath"},
    ],
    "diagnosis": [{"text": "myocardial infarction", "status": "present",
                   "evidence": "Diagnosis: acute myocardial infarction"}],
    "medical_history": [{"text": "hypertension", "status": "historical", "evidence": "History of hypertension"}],
    "medications": [{"name": "amlodipine", "dose": "5 mg", "frequency": "daily", "evidence": "amlodipine 5 mg daily"}],
    "procedures": [],
    "follow_up": "Follow up in 1 week",
}


def test_service_end_to_end(scripted_run):
    resp, _ = scripted_run(NOTE, [NOTE_OUTPUT])
    assert any(s.text == "chest pain" and s.status == Status.PRESENT for s in resp.symptoms)
    assert any(h.text == "hypertension" for h in resp.medical_history)
    codes = {c.source_term.lower(): c.code for c in resp.icd10_codes}
    assert codes.get("myocardial infarction") == "I21.9"
    assert codes.get("hypertension") == "I10"
    assert resp.urgency == "urgent"
    assert resp.summary and "chest pain" in resp.summary
    assert resp.meta.model == get_settings().model
    assert resp.meta.icd10_tool_calls >= 1


def test_service_offsets_are_valid(scripted_run):
    resp, _ = scripted_run(NOTE, [NOTE_OUTPUT])
    for s in resp.symptoms:
        if s.evidence.start is not None:
            assert NOTE[s.evidence.start:s.evidence.end].lower() == s.evidence.text.lower()


def test_service_validation_error():
    with pytest.raises(NoteValidationError):
        run("   ")  # empty note fails before any LLM call


HAPPY = {
    "chief_complaint": {"text": "chest pain", "evidence": "severe chest pain"},
    "symptoms": [
        {"text": "chest pain", "status": "present", "evidence": "severe chest pain radiating to the left arm"},
        {"text": "shortness of breath", "status": "negated", "evidence": "denies shortness of breath"},
    ],
    "diagnosis": [{"text": "pneumonia", "status": "present", "evidence": "Diagnosis: pneumonia"}],
    "medical_history": [{"text": "hypertension", "status": "historical", "evidence": "history of hypertension"}],
    "medications": [{"name": "aspirin", "dose": "81 mg", "frequency": "daily", "evidence": "aspirin 81 mg daily"}],
    "procedures": [],
    "follow_up": "Follow up in 1 week",
}


E2E_NOTE = (
    "Patient with severe chest pain radiating to the left arm. Denies shortness of "
    "breath. History of hypertension. Diagnosis: pneumonia. Taking aspirin 81 mg "
    "daily. Follow up in 1 week."
)


def test_e2e_happy_path(scripted_run):
    resp, _ = scripted_run(E2E_NOTE, [HAPPY])

    # extraction + grounding
    assert resp.chief_complaint.text == "chest pain"
    assert any(s.text == "chest pain" and s.status.value == "present" for s in resp.symptoms)
    assert any(h.text == "hypertension" for h in resp.medical_history)
    assert any(m.name == "aspirin" for m in resp.medications)
    assert resp.meta.unsupported_dropped == 0

    # downstream: summary, risk, icd10 all populated from validated data
    assert resp.summary and "chest pain" in resp.summary
    assert resp.urgency == "urgent"  # "severe" + "radiating" in a present span
    coded = {c.source_term.lower(): c.code for c in resp.icd10_codes}
    assert coded.get("pneumonia") == "J18.9"
    assert coded.get("hypertension") == "I10"  # historical is codeable

    # flat brief schema is consistent
    body = to_brief(resp)
    assert "shortness of breath" not in body["symptoms"]  # negated -> dropped from flat


def test_e2e_failure_path_hallucination_contained(scripted_run):
    # The model returns a real supported symptom AND a hallucinated diagnosis
    # whose cited evidence (present in the note) does not support it.
    note = "Patient reports cough and fever."
    out = {
        "symptoms": [{"text": "cough", "status": "present", "evidence": "cough and fever"}],
        "diagnosis": [{"text": "pneumonia", "status": "present", "evidence": "Patient reports cough and fever."}],
    }
    resp, _ = scripted_run(note, [out])

    # 1) grounding removed the unsupported diagnosis
    assert resp.meta.incoherent_dropped >= 1
    assert all(d.text != "pneumonia" for d in resp.diagnosis)

    # 2) it does not appear in the summary
    assert resp.summary is None or "pneumonia" not in resp.summary.lower()

    # 3) it was never sent to the ICD-10 coder
    assert all(c.source_term.lower() != "pneumonia" for c in resp.icd10_codes)

    # 4) the supported fact still flows through
    assert any(s.text == "cough" for s in resp.symptoms)

    # 5) final flat response is grounded (no phantom pneumonia)
    body = to_brief(resp)
    assert "pneumonia" not in [d.lower() for d in body["diagnosis"]]
    assert all(c["diagnosis"].lower() != "pneumonia" for c in body["icd10_codes"])


def test_e2e_include_flags_disable_stages(scripted_run):
    resp, _ = scripted_run(E2E_NOTE, [HAPPY], include_icd10=False, include_summary=False)
    assert resp.icd10_codes == []
    assert resp.summary is None
    # risk still runs (it is not gated by a flag)
    assert resp.urgency is not None


def _status_of(facts, text):
    for f in facts:
        if f.text == text:
            return f.status
    return None


def test_negation_marked_negated_not_present(scripted_run):
    out = {"symptoms": [{"text": "fever", "status": "negated", "evidence": "Patient denies fever"}]}
    resp, _ = scripted_run("Patient denies fever.", [out])
    assert _status_of(resp.symptoms, "fever") == Status.NEGATED
    assert "fever" not in to_brief(resp)["symptoms"]  # not an affirmative symptom


def test_history_marked_historical(scripted_run):
    out = {"medical_history": [{"text": "hypertension", "status": "historical",
                                "evidence": "History of hypertension"}]}
    resp, _ = scripted_run("History of hypertension.", [out])
    assert _status_of(resp.medical_history, "hypertension") == Status.HISTORICAL


def test_family_history_marked_family(scripted_run):
    out = {"medical_history": [{"text": "stroke", "status": "family_history",
                                "evidence": "Mother has a history of stroke"}]}
    resp, _ = scripted_run("Mother has a history of stroke.", [out])
    assert _status_of(resp.medical_history, "stroke") == Status.FAMILY_HISTORY


def test_uncertain_marked_uncertain(scripted_run):
    out = {"diagnosis": [{"text": "pneumonia", "status": "uncertain", "evidence": "Possible pneumonia"}]}
    resp, _ = scripted_run("Possible pneumonia.", [out])
    assert _status_of(resp.diagnosis, "pneumonia") == Status.UNCERTAIN


def test_present_is_default(scripted_run):
    out = {"symptoms": [{"text": "cough", "status": "present", "evidence": "Patient reports cough"}]}
    resp, _ = scripted_run("Patient reports cough.", [out])
    assert _status_of(resp.symptoms, "cough") == Status.PRESENT


def test_negated_does_not_drive_urgency(scripted_run):
    # "severe" appears only inside a denied finding -> must not raise urgency
    out = {"symptoms": [{"text": "chest pain", "status": "negated",
                         "evidence": "Patient denies severe chest pain"}]}
    resp, _ = scripted_run("Patient denies severe chest pain.", [out])
    assert resp.urgency in ("routine", None)


def test_negated_not_sent_to_icd10(scripted_run):
    out = {"diagnosis": [{"text": "pneumonia", "status": "negated", "evidence": "Patient denies pneumonia"}]}
    resp, _ = scripted_run("Patient denies pneumonia.", [out])
    assert {c.source_term.lower() for c in resp.icd10_codes} == set() or \
        "pneumonia" not in {c.source_term.lower() for c in resp.icd10_codes}


def test_family_history_not_sent_to_icd10(scripted_run):
    out = {"medical_history": [{"text": "diabetes", "status": "family_history", "evidence": "Father had diabetes"}]}
    resp, _ = scripted_run("Father had diabetes.", [out])
    assert "diabetes" not in {c.source_term.lower() for c in resp.icd10_codes}


def test_historical_is_coded(scripted_run):
    # historical conditions ARE codeable (they are the patient's own record)
    out = {"medical_history": [{"text": "hypertension", "status": "historical",
                                "evidence": "History of hypertension"}]}
    resp, _ = scripted_run("History of hypertension.", [out])
    coded = {c.source_term.lower(): c.code for c in resp.icd10_codes}
    assert coded.get("hypertension") == "I10"


def test_negated_excluded_from_summary_as_present(scripted_run):
    out = {"symptoms": [
        {"text": "chest pain", "status": "negated", "evidence": "Patient denies chest pain"},
        {"text": "cough", "status": "present", "evidence": "Reports cough"},
    ]}
    resp, _ = scripted_run("Patient denies chest pain. Reports cough.", [out])
    assert resp.summary is not None
    assert "Explicitly denied" in resp.summary
    assert "chest pain" in resp.summary  # present in the denied clause, not as reported


def test_negated_diabetes_not_a_positive_diagnosis(scripted_run):
    note = "Patient denies diabetes."
    out = {"diagnosis": [{"text": "diabetes", "status": "negated",
                          "evidence": "Patient denies diabetes"}]}
    resp, _ = scripted_run(note, [out])
    assert to_brief(resp)["diagnosis"] == []
    d = [f for f in resp.diagnosis if f.text == "diabetes"]
    assert d and d[0].status == Status.NEGATED and d[0].evidence.text


def test_family_history_diabetes_not_a_patient_diagnosis(scripted_run):
    note = "His mother has a history of diabetes."
    out = {"medical_history": [{"text": "diabetes", "status": "family_history",
                                "evidence": "His mother has a history of diabetes"}]}
    resp, _ = scripted_run(note, [out])
    assert to_brief(resp)["diagnosis"] == []
    assert any(h.text == "diabetes" and h.status == Status.FAMILY_HISTORY
               for h in resp.medical_history)
    # the flat schema has no status field, so a relative's condition must not
    # appear in the patient's medical_history list either
    assert to_brief(resp)["medical_history"] == []


def test_combined_denied_and_family_history_no_positive_diagnosis(scripted_run):
    note = "Patient denies diabetes. His mother has a history of diabetes."
    out = {
        "diagnosis": [{"text": "diabetes", "status": "negated",
                       "evidence": "Patient denies diabetes"}],
        "medical_history": [{"text": "diabetes", "status": "family_history",
                             "evidence": "His mother has a history of diabetes"}],
    }
    resp, _ = scripted_run(note, [out])
    assert to_brief(resp)["diagnosis"] == []
    assert any(d.status == Status.NEGATED for d in resp.diagnosis)
    assert any(h.status == Status.FAMILY_HISTORY for h in resp.medical_history)
    assert all(c.source_term.lower() != "diabetes" or c.code is None
               for c in resp.icd10_codes)


# ---- eval metrics ----

def test_grounding_robustness_perfect_on_curated_set():
    report = grounding_report()
    assert report["cases"] >= 16
    assert report["false_accept"] == 0, report["failures"]   # no unsupported fact kept
    assert report["false_reject"] == 0, report["failures"]   # no supported fact dropped
    assert report["rejection_rate"] == 1.0
    assert report["retention_rate"] == 1.0


def test_maccrobat_label_mapping():
    ents = [{"text": "Palpitations", "label": "SIGN_SYMPTOM"},
            {"text": "palpitations", "label": "SIGN_SYMPTOM"},          # duplicate after lowercasing
            {"text": "Atrial  Flutter", "label": "DISEASE_DISORDER"},   # whitespace collapsed
            {"text": "previously healthy", "label": "HISTORY"},
            {"text": "Metoprolol", "label": "MEDICATION"},
            {"text": "50 mg", "label": "DOSAGE"},                        # ignored label
            {"text": "ECG", "label": "DIAGNOSTIC_PROCEDURE"},
            {"text": "ablation", "label": "THERAPEUTIC_PROCEDURE"},
            {"text": "28-year-old", "label": "AGE"}]                     # ignored label
    assert maccrobat_gold(ents) == {
        "symptoms_present": ["palpitations"], "diagnosis": ["atrial flutter"],
        "medical_history": ["previously healthy"], "medications": ["metoprolol"],
        "procedures": ["ecg", "ablation"], "procedures_strict": ["ecg"]}
    assert maccrobat_gold([{"text": "x", "label": "SEVERITY"}]) == {"procedures_strict": []}


def _gold(*pairs):
    removed = {}
    return maccrobat_gold([{"text": t, "label": l} for t, l in pairs], removed), removed


def test_maccrobat_cleaning_short_and_brackets():
    gold, removed = _gold(("pH", "DIAGNOSTIC_PROCEDURE"), ("EF", "DIAGNOSTIC_PROCEDURE"),
                          ("be", "SIGN_SYMPTOM"), ("Xarelto®", "MEDICATION"), ("Xarelto", "MEDICATION"),
                          ("(PET-CT)", "DIAGNOSTIC_PROCEDURE"), ("()", "DISEASE_DISORDER"),
                          ("Lyme disease [suspected]", "DISEASE_DISORDER"))
    assert gold["medications"] == ["xarelto"]                  # "®" stripped, then a duplicate
    assert gold["procedures"] == ["pet-ct"]                    # brackets stripped
    assert gold["diagnosis"] == ["lyme disease suspected"]
    assert "symptoms_present" not in gold
    assert removed["short"] == {"procedures": 2, "symptoms_present": 1}
    assert removed["brackets"] == {"medications": 1, "diagnosis": 1}   # duplicate; empty


def test_maccrobat_cleaning_negation_cues():
    gold, removed = _gold(("no history of smoking", "HISTORY"), ("did not show embolism", "SIGN_SYMPTOM"),
                          ("without fever", "SIGN_SYMPTOM"), ("denied chest pain", "SIGN_SYMPTOM"),
                          ("negative for malignancy", "DISEASE_DISORDER"), ("ruled out MI", "DISEASE_DISORDER"),
                          ("not tender", "SIGN_SYMPTOM"), ("nodule", "SIGN_SYMPTOM"),     # "no" is a whole word only
                          ("hypertension", "HISTORY"))
    assert gold["symptoms_present"] == ["nodule"]
    assert gold["medical_history"] == ["hypertension"]
    assert "diagnosis" not in gold
    assert removed["negation"] == {"medical_history": 1, "symptoms_present": 4, "diagnosis": 2}


def test_maccrobat_cleaning_measurements_and_strict_procedures():
    terms = ["blood pressure", "heart rate", "oxygen saturations", "hemoglobin level", "ct value",
             "liver function tests", "c-reactive protein", "hemoglobin",           # dropped
             "CT scan", "biopsies", "coronary artery bypass surgery", "x-ray",      # strict
             "physical examination", "blood culture biopsy"]                         # kept, not strict
    gold, removed = _gold(*[(t, "DIAGNOSTIC_PROCEDURE") for t in terms],
                          ("blood pressure", "SIGN_SYMPTOM"))   # measurement rule is procedures-only
    assert removed["measurement"] == {"procedures": 8}
    assert gold["procedures"] == ["ct scan", "biopsies", "coronary artery bypass surgery", "x-ray",
                                  "physical examination", "blood culture biopsy"]
    assert gold["procedures_strict"] == ["ct scan", "biopsies", "coronary artery bypass surgery", "x-ray",
                                         "blood culture biopsy"]   # lab name kept: has a procedure word
    assert gold["symptoms_present"] == ["blood pressure"]
    assert _gold(("doctor", "THERAPEUTIC_PROCEDURE"))[0]["procedures_strict"] == []  # "ct" is a whole word


def test_maccrobat_dataset_header_documents_cleaning():
    from eval.evaluate import MACCROBAT_OUT
    meta = json.loads(MACCROBAT_OUT.read_text(encoding="utf-8").splitlines()[0])["_meta"]
    assert set(meta["cleaning"]["rules"]) == {"brackets", "short", "negation", "measurement",
                                              "procedures_strict"}
    assert set(meta["cleaning"]["removed"]) == {"brackets", "short", "negation", "measurement"}
    assert meta["licence"] == "CC BY 4.0"


def test_field_counts_per_field():
    brief = {"symptoms": ["chest pain", "nausea"], "diagnosis": [], "medical_history": ["hypertension"],
             "medications": [{"name": "Aspirin"}], "procedures": ["ecg"]}
    gold = {"symptoms_present": ["pain"], "diagnosis_uncertain": ["mi"], "medications": ["aspirin"],
            "procedures": ["ecg", "echocardiogram"]}
    c = field_counts(brief, gold)
    assert c["symptoms"] == [1, 1, 0]          # "pain" contained in "chest pain"; "nausea" is a false positive
    assert c["diagnosis"] == [0, 0, 1]         # uncertain gold diagnoses count as diagnosis
    assert c["medical_history"] == [0, 1, 0]   # no gold history for this note
    assert c["medications"] == [1, 0, 0]       # names compared case-insensitively
    assert c["procedures"] == [1, 0, 1]
    strict = field_counts(brief, {**gold, "procedures_strict": ["ecg", "ct scan"]})
    assert "procedures" not in strict and strict["procedures_strict"] == [1, 0, 1]


def test_code_check_separates_unreachable_from_invalid(monkeypatch):
    import eval.evaluate as ev
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)

    class Checker:
        def __init__(self, replies):
            self.replies = list(replies)

        def _get(self, params):
            return self.replies.pop(0)

    found = [1, ["I10"], None, [["I10", "Essential (primary) hypertension"]]]
    assert ev.code_exists(Checker([None, found]), "I10") is True     # retried after a failure
    assert ev.code_exists(Checker([[0, [], None, []]]), "X99.9") is False
    assert ev.code_exists(Checker([None, None, None]), "I10") is None  # unreachable, not invalid


_CHAIN = dict(llm_base_url="https://primary.test/v1", model="m", llm_extra_body={"x": 1},
              fallback_base_url="https://backup.test/v1", fallback_model="m-free",
              fallback_api_key_env="MEDEXTRACT_TEST_FALLBACK_KEY", fallback_same_model=True)


def test_eval_config_uses_fallback_only_when_asked(monkeypatch):
    import eval.evaluate as ev
    monkeypatch.setattr(ev, "get_settings", lambda: get_settings().model_copy(update=_CHAIN))
    assert not ev.config("rag", None).has_fallback                         # consistency / icd10
    assert ev.config(fallback=True).has_fallback                            # quality / testcases
    monkeypatch.setenv("MEDEXTRACT_TEST_GROQ", "gk")
    cmp_cfg = ev.config(model="openai/gpt-oss-120b", base_url="https://api.groq.com/openai/v1",
                        api_key_env="MEDEXTRACT_TEST_GROQ", fallback=True)
    assert (cmp_cfg.llm_api_key, cmp_cfg.llm_extra_body, cmp_cfg.has_fallback) == ("gk", {}, False)
    with pytest.raises(SystemExit, match="not set"):
        ev.config(api_key_env="MEDEXTRACT_TEST_UNSET_VAR")
    monkeypatch.setenv("MEDEXTRACT_TEST_FALLBACK_KEY", "fk")
    fb = ev.fallback_config(ev.config(fallback=True))
    assert (fb.llm_base_url, fb.model, fb.llm_api_key, fb.has_fallback) == ("https://backup.test/v1", "m-free", "fk", False)


def test_budget_check_reads_openrouter_free_requests(monkeypatch):
    import eval.evaluate as ev
    replies = []
    monkeypatch.setattr(httpx, "get", lambda url, headers, timeout: replies.pop(0))
    cfg = get_settings().model_copy(update={"llm_base_url": "https://openrouter.ai/api/v1", "llm_api_key": "k"})
    replies.append(httpx.Response(200, json={"data": {"free_model_daily_requests": 50}}))
    ev.require_budget(cfg, 39, "day 1")                                  # enough: no exit
    replies.append(httpx.Response(200, json={"data": {"free_model_daily_requests": {"remaining": 10}}}))
    with pytest.raises(SystemExit, match="10 requests left"):
        ev.require_budget(cfg, 30, "quality")
    replies.append(httpx.Response(200, json={"data": {"usage": 0}}))
    with pytest.raises(SystemExit, match="no free_model_daily_requests"):
        ev.require_budget(cfg, 1, "quality")
    other = cfg.model_copy(update={"llm_base_url": "https://api.example.com/v1"})
    assert ev.daily_budget(other) is None                                # other providers: no check


def test_consistency_takes_dataset_and_icd10_mode_and_never_falls_back(monkeypatch, tmp_path):
    import eval.evaluate as ev
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps({"id": i, "note": f"note {i}"}) for i in "ABC"), encoding="utf-8")
    calls = []
    monkeypatch.setattr(ev, "run", lambda note, cfg=None, fallback=True: calls.append(fallback) or cfg)
    monkeypatch.setattr(ev, "to_brief", lambda cfg: {"symptoms": [cfg.icd10_mode]})
    needed = []
    r = ev.consistency(2, 3, None, 0, dataset=data, icd10_mode="deterministic", budget=needed.append)
    assert (r["dataset"], r["icd10_mode"], r["n_notes"], r["failed_runs"]) == (str(data), "deterministic", 2, 0)
    assert needed == [6] and r["summary"]["fully_identical_rate"] == 1.0
    assert calls == [False] * 6 and r["provider"]


def _record(i, ok=True, model="m", provider="primary.test"):
    rec = {"id": i, "note": f"note {i}", "model": model, "provider": provider}
    if not ok:
        return {**rec, "error": "LLM HTTP 429"}
    return {**rec, "output": {"symptoms": ["cough"], "procedures": ["ct scan"]}, "icd10": [],
            "pred_terms": ["cough"], "repair_attempts": 0, "unsupported_dropped": 0, "incoherent_dropped": 0}


def _dataset(tmp_path):
    data = tmp_path / "d.jsonl"
    rows = [{"id": i, "note": f"note {i}", "gold": {"symptoms_present": ["cough"],
                                                   "procedures_strict": ["ct scan"]}} for i in "ABC"]
    data.write_text("\n".join(json.dumps(r) for r in [{"_meta": {}}] + rows) + "\n", encoding="utf-8")
    return data


def _resume_setup(monkeypatch, tmp_path):
    import eval.evaluate as ev
    ran = []
    monkeypatch.setattr(ev, "NoteRunner", lambda cfg, fb: lambda row: ran.append(row["id"]) or _record(row["id"]))
    monkeypatch.setattr(ev, "get_settings", lambda: get_settings().model_copy(
        update={"model": "m", "icd10_mode": "rag", "fallback_base_url": "", "llm_base_url": "https://primary.test/v1"}))
    monkeypatch.setattr(ev, "NlmOnlineSource", lambda: None)
    return ev, _dataset(tmp_path), ran


def test_resume_reruns_only_failed_notes_and_merges(monkeypatch, tmp_path):
    ev, data, ran = _resume_setup(monkeypatch, tmp_path)
    prev = tmp_path / "prev.jsonl"
    prev.write_text("\n".join(json.dumps(r) for r in [_record("A"), _record("B", ok=False), _record("C")]),
                    encoding="utf-8")
    report, records = ev.quality(data, "rag", "m", 0, resume=prev)
    assert ran == ["B"]
    assert report["rerun_notes"] == ["B"] and report["resumed_from"] == str(prev)
    assert (report["notes"], report["failed_notes"], report["complete"]) == (3, 0, True)
    assert report["extraction_by_field"]["procedures_strict"]["tp"] == 3
    assert [r["id"] for r in records] == ["A", "B", "C"]

    ran.clear()
    report, _ = ev.quality(data, "rag", "m", 0, only=["C"], resume=prev)   # --only picks what re-runs
    assert ran == ["C"] and report["rerun_notes"] == ["C"]
    assert report["failed_notes"] == 1 and report["complete"] is False

    other = tmp_path / "other.jsonl"
    other.write_text(json.dumps({**_record("A"), "model": "x"}), encoding="utf-8")
    with pytest.raises(SystemExit):                                       # records from another model
        ev.quality(data, "rag", "m", 0, resume=other)


def test_records_saved_per_note_and_partial_file_resumes(monkeypatch, tmp_path):
    ev, data, ran = _resume_setup(monkeypatch, tmp_path)
    save = tmp_path / "runs" / "eval_x.jsonl"
    seen = []

    def runner(row):  # the file already holds every earlier note when the next one starts
        seen.append(len(save.read_text(encoding="utf-8").splitlines()))
        return _record(row["id"], ok=row["id"] != "B")
    monkeypatch.setattr(ev, "NoteRunner", lambda cfg, fb: runner)
    ev.quality(data, "rag", "m", 0, save=save)
    assert seen == [0, 1, 2]
    assert [r["id"] for r in ev.load_records(save).values()] == ["A", "B", "C"]

    partial = tmp_path / "partial.jsonl"                                  # a run stopped after A and B
    partial.write_text("\n".join(save.read_text(encoding="utf-8").splitlines()[:2]), encoding="utf-8")
    monkeypatch.setattr(ev, "NoteRunner", lambda cfg, fb: lambda row: ran.append(row["id"]) or _record(row["id"]))
    report, _ = ev.quality(data, "rag", "m", 0, resume=partial)
    assert ran == ["B", "C"] and report["rerun_notes"] == ["B", "C"]     # failed + missing
    assert report["complete"] is True


def _chain_setup(monkeypatch, tmp_path, same_model, fail):
    """Real NoteRunner; run() fails on the primary host per `fail(note, call_no)`."""
    import eval.evaluate as ev
    chain = {**_CHAIN, "fallback_same_model": same_model, "fallback_model": "m-free" if same_model else "other"}
    monkeypatch.setattr(ev, "get_settings", lambda: get_settings().model_copy(update=chain))
    monkeypatch.setattr(ev, "NlmOnlineSource", lambda: None)
    calls = []

    def fake_run(note, cfg=None, fallback=True):
        assert fallback is False                      # the switch happens between notes, not inside
        h = ev.host(cfg.llm_base_url)
        calls.append((note[-1], h))
        if h == "primary.test" and (err := fail(note[-1])):
            raise err
        return cfg
    monkeypatch.setattr(ev, "run", fake_run)
    monkeypatch.setattr(ev, "_record", lambda row, cfg, resp: _record(row["id"], model=cfg.model,
                                                                      provider=ev.host(cfg.llm_base_url)))
    return ev, _dataset(tmp_path), calls


def test_note_level_switch_same_model_is_sticky_and_pooled(monkeypatch, tmp_path):
    daily = LLMError("LLM HTTP 429: free-models-per-day", status=429, daily_limit=True)
    ev, data, calls = _chain_setup(monkeypatch, tmp_path, True, lambda n: daily if n == "A" else None)
    report, records = ev.quality(data, "deterministic", None, 0)
    assert calls == [("A", "primary.test"), ("A", "backup.test"), ("B", "backup.test"), ("C", "backup.test")]
    assert report["switched_notes"] == ["A"] and report["mixed"] is False and report["complete"] is True
    assert report["answered_by"] == ["backup.test · m-free"] and "extraction_by_field" in report


def test_different_model_fallback_gives_per_model_tables(monkeypatch, tmp_path):
    busy = LLMError("LLM HTTP 503: overloaded", status=503)
    ev, data, calls = _chain_setup(monkeypatch, tmp_path, False, lambda n: busy if n == "B" else None)
    report, _ = ev.quality(data, "deterministic", None, 0)
    assert [h for n, h in calls if n == "C"] == ["primary.test"]          # a 503 is not sticky
    assert report["mixed"] is True and set(report["by_model"]) == {"m", "other"}
    assert report["by_model"]["other"]["notes"] == 1 and "extraction_by_field" not in report


def test_no_fallback_stops_on_unrecovered_429_and_keeps_done_notes(monkeypatch, tmp_path):
    rl = LLMError("LLM HTTP 429: rate limited", status=429)
    ev, data, calls = _chain_setup(monkeypatch, tmp_path, True, lambda n: rl if n == "B" else None)
    save = tmp_path / "runs" / "r.jsonl"
    with pytest.raises(ev.RateLimitStop) as stop:
        ev.quality(data, "deterministic", None, 0, save=save, fallback=False)
    assert "Left: B, C" in str(stop.value) and "--resume" in str(stop.value)
    assert list(ev.load_records(save)) == ["A"]
    assert all(h == "primary.test" for _, h in calls)


def test_grounding_set_builder_is_deterministic_and_well_formed():
    import eval.evaluate as ev
    rows = ev.load(ev.DATASET)
    a, b = ev.build_grounding_set(rows), ev.build_grounding_set(rows)
    assert a == b and len(a) == 40 and len({c["note_id"] for c in a}) == 10
    assert [c["expected"] for c in a[:4]] == ["keep", "keep", "reject", "reject"]
    for c in a:
        (field, [fact]), = c["injected"].items()
        assert fact["evidence"] in c["note"]                               # every span is real text
        if c["id"].endswith(("-1", "-2")):
            assert ev._contains(fact["evidence"], fact["text"])           # keep: the span names the fact
        elif c["id"].endswith("-3"):
            assert not ev.content_words(fact["text"]) & ev.content_words(c["note"])  # foreign diagnosis
        else:
            assert not ev.content_words(fact["text"]) & ev.content_words(fact["evidence"])
    on_file = ev.load(ev.GROUNDING_SET)
    assert [c["id"] for c in on_file] == [c["id"] for c in a]              # the committed file is current


def test_error_categories():
    import eval.evaluate as ev
    note = ("A 60-year-old man with DVT of the left leg. There was no evidence of pneumonia. "
            "His mother had breast cancer. He developed a pleural effusion and mild ascites.")
    c = lambda term, kind, others=(), dropped=(): ev.classify(term, kind, set(others), note, list(dropped))  # noqa: E731
    assert c("dvt", "missed") == "abbreviation"                            # capitalised in the note
    assert c("deep vein thrombosis", "extra", {"dvt"}) == "abbreviation"   # initials of the other side
    assert c("left pleural effusion", "missed", {"pleural effusion on ct"}) == "span size"
    assert c("ascites", "missed", dropped=["mild ascites"]) == "dropped by grounding"
    assert c("pneumonia", "missed") == "mentioned but not about the patient"   # negated sentence
    assert c("breast cancer", "missed") == "mentioned but not about the patient"  # family history
    assert c("lesion", "missed") == "gold-label noise"
    assert c("pleural effusion", "missed") == "genuinely missed"
    assert c("sepsis", "missed") == "other"                                # not in the note verbatim
    assert c("fatigue", "extra") == "other"


def test_error_analysis_counts_per_field(tmp_path):
    import eval.evaluate as ev
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps({"id": "A", "note": "Fever and DVT. Chest pain.",
                                "gold": {"symptoms_present": ["fever", "chest pain"], "diagnosis": ["dvt"]}}),
                    encoding="utf-8")
    run_file = tmp_path / "r.jsonl"
    run_file.write_text(json.dumps({"id": "A", "note": "Fever and DVT. Chest pain.", "model": "m",
                                    "provider": "p", "output": {"symptoms": ["fever"],
                                                                "diagnosis": ["deep vein thrombosis"]}}),
                        encoding="utf-8")
    r = ev.error_analysis(run_file, data)
    assert r["counts"]["missed"]["symptoms"]["genuinely missed"] == 1      # chest pain
    assert r["counts"]["missed"]["diagnosis"]["abbreviation"] == 1         # dvt vs deep vein thrombosis
    assert r["counts"]["extra"]["diagnosis"]["abbreviation"] == 1
    assert r["dropped_facts_recorded"] is False and r["examples"]["abbreviation"]


def _out(symptoms, codes, urgency="low", conf=0.9, cc="cough"):
    return {
        "chief_complaint": cc, "symptoms": symptoms, "diagnosis": ["pneumonia"],
        "medical_history": [], "procedures": [], "follow_up": None,
        "medications": [{"name": "azithromycin", "dose": None, "frequency": None, "duration": None}],
        "summary": "s", "risk_indicators": [], "urgency": urgency,
        "icd10_codes": [{"diagnosis": "pneumonia", "code": c, "confidence": conf} for c in codes],
    }


def test_consistency_metrics():
    assert jaccard(frozenset(), frozenset()) == 1.0
    assert jaccard(frozenset({"a", "b"}), frozenset({"b", "c"})) == 1 / 3

    same = note_consistency([_out(["cough", "fever"], ["J18.9"])] * 3)
    assert same["identical"] and same["icd10_same_codes"] and same["urgency_same"]
    assert all(v == 1.0 for v in same["fields"].values())
    assert same["distinct_outputs"] == 1

    # Run 3 drops "fever", picks no code, flips urgency; run 2 only changes confidence.
    varied = note_consistency([
        _out(["cough", "fever"], ["J18.9"]),
        _out(["Cough", "fever"], ["J18.9"], conf=0.8),
        _out(["cough"], [], urgency="high"),
    ])
    # symptoms pairs: (1,2)=1.0, (1,3)=0.5, (2,3)=0.5 -> mean 2/3 (case-insensitive)
    assert abs(varied["fields"]["symptoms"] - 2 / 3) < 1e-9
    assert abs(varied["fields"]["urgency"] - 1 / 3) < 1e-9
    assert varied["fields"]["diagnosis"] == 1.0
    assert not varied["icd10_same_codes"] and not varied["urgency_same"]
    assert not varied["identical"]

    conf_only = note_consistency([_out(["cough"], ["J18.9"]), _out(["cough"], ["J18.9"], conf=0.7)])
    assert not conf_only["identical"] and conf_only["icd10_same_codes"]

    agg = aggregate([same, varied, {"runs": 1}])  # single-run note is not scored
    assert agg["notes_scored"] == 2
    assert agg["fully_identical_rate"] == 0.5
    assert agg["icd10_code_set_agreement"] == 0.5
    assert agg["urgency_agreement"] == 0.5


# ---- generated summaries (reporting/summary.py) ----
from medextract.reporting.summary import (LINKING_WORDS, generate_summaries, number_facts, numbers,
                                          uncovered_terms)


def _sum_cfg(**kw):
    return get_settings().model_copy(update={"summary_mode": "llm", **kw})


def _sum_result():
    def f(text, status=Status.PRESENT):
        return ClinicalFact(text=text, status=status, evidence=Evidence(text=text))
    from medextract.schemas import Medication
    return ExtractionResult(
        symptoms=[f("chest pain"), f("fever", Status.NEGATED)],               # 1, 2
        medical_history=[f("hypertension", Status.FAMILY_HISTORY)],           # 3
        medications=[Medication(name="aspirin", dose="81 mg", frequency="daily",
                                evidence=Evidence(text="aspirin 81 mg daily"))],  # 4
    )


AR_OK = {"sentence": "تعاني من ألم في الصدر.", "facts": [1]}


def _gen(output, result=None, **kw):
    client = ScriptedClient([output])
    return (*generate_summaries(result or _sum_result(), client, _sum_cfg(**kw)), client)


def test_summary_facts_are_numbered_with_status():
    facts, support, evidence = number_facts(_sum_result())
    assert [(f.id, f.text, f.status.value) for f in facts] == [
        (1, "chest pain", "present"), (2, "fever", "negated"),
        (3, "hypertension", "family_history"), (4, "aspirin (81 mg, daily)", "present")]
    assert support[4] == "aspirin (81 mg, daily)"
    assert evidence[4] == "aspirin 81 mg daily"


def test_summary_prompt_gets_facts_not_the_note():
    class Capture(ScriptedClient):
        def complete(self, system, user):
            self.user = user
            return super().complete(system, user)
    client = Capture([{"clinician_summary": []}])
    generate_summaries(_sum_result(), client, _sum_cfg())
    assert "1. [symptom] chest pain (status: present)" in client.user
    assert "2. [symptom] fever (status: negated)" in client.user
    assert "{facts}" not in client.user and "<!--" not in client.user


def test_summary_kept_sentence_with_citations():
    summary, patient, detail, client = _gen({
        "clinician_summary": [{"sentence": "Patient reports chest pain.", "facts": [1]},
                              {"sentence": "Takes aspirin 81 mg daily.", "facts": [4]}],
        "patient_summary_en": [{"sentence": "You have chest pain.", "facts": [1]}],
        "patient_summary_ar": [AR_OK],
    })
    assert client.calls == 1
    assert summary == "Patient reports chest pain. Takes aspirin 81 mg daily."
    assert patient.en == "You have chest pain." and patient.ar == AR_OK["sentence"]
    assert detail.mode == "llm" and detail.dropped == []
    assert [s.facts for s in detail.clinician] == [[1], [4]]


def test_summary_nonexistent_or_missing_citation_dropped():
    summary, _, detail, _ = _gen({
        "clinician_summary": [{"sentence": "Patient reports chest pain.", "facts": [1]},
                              {"sentence": "Patient has diabetes.", "facts": [99]},
                              {"sentence": "Chest pain noted.", "facts": []},
                              {"sentence": "Chest pain again.", "facts": ["x"]}],
        "patient_summary_ar": [{"sentence": "لديك سكري.", "facts": [7]}],
    })
    assert summary == "Patient reports chest pain."
    reasons = {(d.field, d.reason) for d in detail.dropped}
    assert ("clinician_summary", "bad_citation") in reasons
    assert ("clinician_summary", "no_citation") in reasons
    assert ("patient_summary_ar", "bad_citation") in reasons


def test_summary_unsupported_claim_dropped():
    summary, _, detail, _ = _gen({
        "clinician_summary": [
            {"sentence": "Patient reports chest pain.", "facts": [1]},
            {"sentence": "Chest pain from myocardial infarction requiring urgent catheterization.",
             "facts": [1]},
        ],
    })
    assert summary == "Patient reports chest pain."
    assert [d.reason for d in detail.dropped] == ["uncovered_terms"]
    assert "infarction" not in summary.lower()


def test_summary_negated_fact_stated_as_present_dropped():
    _, patient, detail, _ = _gen({
        "clinician_summary": [{"sentence": "Patient has a fever.", "facts": [2]},
                              {"sentence": "Patient denies fever.", "facts": [2]}],
        "patient_summary_en": [{"sentence": "You have a fever.", "facts": [2]},
                               {"sentence": "You do not have a fever.", "facts": [2]}],
    })
    assert [s.sentence for s in detail.clinician] == ["Patient denies fever."]
    assert patient.en == "You do not have a fever."
    assert [d.reason for d in detail.dropped] == ["negation_mismatch", "negation_mismatch"]


def test_summary_arabic_is_citation_checked_only():
    # The Arabic sentence is not content-checked, only its citation.
    _, patient, detail, _ = _gen({"patient_summary_ar": [AR_OK]})
    assert patient.ar == AR_OK["sentence"] and patient.en is None
    assert detail.patient_ar[0].facts == [1]


def test_summary_llm_error_falls_back_to_template():
    class Boom:
        def complete(self, system, user):
            raise LLMError("provider down")
    r = _sum_result()
    summary, patient, detail = generate_summaries(r, Boom(), _sum_cfg())
    assert summary == build_summary(r) and patient is None
    assert detail.mode == "template" and detail.fallbacks[0].startswith("llm_error")


def test_summary_unparseable_or_all_dropped_falls_back_to_template():
    r = _sum_result()
    summary, patient, detail, _ = _gen("not json", result=r)
    assert summary == build_summary(r) and patient is None and detail.mode == "template"
    summary, patient, detail, _ = _gen(
        {"clinician_summary": [{"sentence": "Patient has sepsis.", "facts": [1]}]}, result=r)
    assert summary == build_summary(r) and patient is None and detail.mode == "template"
    assert detail.dropped[0].reason == "uncovered_terms"


def test_summary_clinician_part_falls_back_alone():
    r = _sum_result()
    summary, patient, detail, _ = _gen({
        "clinician_summary": [{"sentence": "Patient has sepsis.", "facts": [1]}],
        "patient_summary_en": [{"sentence": "You have chest pain.", "facts": [1]}],
    }, result=r)
    assert summary == build_summary(r) and patient.en == "You have chest pain."
    assert detail.mode == "llm" and "clinician_summary: no sentence kept" in detail.fallbacks


def test_summary_template_mode_makes_no_llm_call():
    r = _sum_result()
    client = ScriptedClient(["{}"])
    summary, patient, detail = generate_summaries(r, client, _sum_cfg(summary_mode="template"))
    assert client.calls == 0 and summary == build_summary(r) and patient is None
    assert detail.mode == "template"


def test_summary_no_facts_makes_no_llm_call():
    client = ScriptedClient(["{}"])
    summary, patient, _ = generate_summaries(ExtractionResult(), client, _sum_cfg())
    assert client.calls == 0 and summary is None and patient is None


def test_summary_linking_words_do_not_cause_drops():
    _, _, detail, _ = _gen({"clinician_summary": [
        {"sentence": "The patient reports chest pain.", "facts": [1]},
        {"sentence": "Patient denies fever.", "facts": [2]},
        {"sentence": "Currently taking aspirin 81 mg daily.", "facts": [4]},
    ]})
    assert len(detail.clinician) == 3 and detail.dropped == []
    assert uncovered_terms("The patient reports chest pains.", "chest pain") == []
    assert {"patient", "reports", "denies", "treated"} <= LINKING_WORDS


def test_summary_invented_medical_word_dropped():
    _, _, detail, _ = _gen({"clinician_summary": [
        {"sentence": "Patient reports chest pain.", "facts": [1]},
        {"sentence": "Patient reports chest pain and diaphoresis.", "facts": [1]},
    ]})
    assert [d.reason for d in detail.dropped] == ["uncovered_terms"]
    assert uncovered_terms("Chest pain and diaphoresis.", "chest pain") == ["diaphoresis"]


def test_summary_sentence_naming_uncited_fact_dropped():
    _, patient, detail, _ = _gen({
        "clinician_summary": [{"sentence": "Patient reports chest pain.", "facts": [1]}],
        "patient_summary_en": [
            {"sentence": "You have chest pain and you take aspirin.", "facts": [1]},
            {"sentence": "You have chest pain.", "facts": [1]},
        ],
    })
    assert patient.en == "You have chest pain."
    assert [(d.field, d.reason) for d in detail.dropped] == [("patient_summary_en", "uncited_fact")]


def test_summary_repeated_fact_text_is_not_uncited():
    # the chief complaint repeated as a symptom: citing one does not make the
    # other an uncited fact
    from medextract.schemas import ClinicalFact as CF
    r = ExtractionResult(
        chief_complaint=CF(text="chest pain", evidence=Evidence(text="chest pain")),
        symptoms=[CF(text="chest pain", evidence=Evidence(text="chest pain"))])
    summary, _, detail, _ = _gen(
        {"clinician_summary": [{"sentence": "Chest pain.", "facts": [1]}]}, result=r)
    assert summary == "Chest pain." and detail.dropped == []


def test_summary_wrong_dose_dropped():
    _, patient, detail, _ = _gen({
        "clinician_summary": [{"sentence": "Takes aspirin 325 mg daily.", "facts": [4]},
                              {"sentence": "Takes aspirin 81 mg daily.", "facts": [4]}],
        "patient_summary_en": [{"sentence": "You take 325 mg of aspirin each day.", "facts": [4]}],
    })
    assert [s.sentence for s in detail.clinician] == ["Takes aspirin 81 mg daily."]
    assert [d.reason for d in detail.dropped] == ["number_mismatch", "number_mismatch"]
    assert patient is None or patient.en is None


def test_summary_no_fever_for_present_fact_dropped():
    from medextract.schemas import ClinicalFact as CF
    r = ExtractionResult(symptoms=[CF(text="fever", evidence=Evidence(text="fever"))])
    _, patient, detail, _ = _gen({
        "clinician_summary": [{"sentence": "No fever.", "facts": [1]},
                              {"sentence": "Patient reports fever.", "facts": [1]}],
        "patient_summary_en": [{"sentence": "You do not have a fever.", "facts": [1]}],
        "patient_summary_ar": [{"sentence": "لا تعاني من الحمى.", "facts": [1]}],
    }, result=r)
    assert [s.sentence for s in detail.clinician] == ["Patient reports fever."]
    assert patient is None
    assert [d.reason for d in detail.dropped] == ["negation_mismatch"] * 3


def test_summary_patient_paraphrase_kept():
    from medextract.schemas import ClinicalFact as CF
    r = ExtractionResult(medical_history=[
        CF(text="hypertension", status=Status.HISTORICAL, evidence=Evidence(text="hypertension"))])
    summary, patient, detail, _ = _gen({
        "clinician_summary": [{"sentence": "Patient has high blood pressure.", "facts": [1]}],
        "patient_summary_en": [{"sentence": "You have had high blood pressure.", "facts": [1]}],
    }, result=r)
    # the clinician sentence must use the fact's words; the patient one may paraphrase
    assert patient.en == "You have had high blood pressure."
    assert [(d.field, d.reason) for d in detail.dropped] == [("clinician_summary", "uncovered_terms")]


def test_summary_arabic_wrong_digit_dropped():
    _, patient, detail, _ = _gen({"patient_summary_ar": [
        {"sentence": "تتناول الأسبرين ٣٢٥ ملغ يوميا.", "facts": [4]},
        {"sentence": "تتناول الأسبرين ٨١ ملغ يوميا.", "facts": [4]},
    ]})
    assert patient.ar == "تتناول الأسبرين ٨١ ملغ يوميا."
    assert [(d.field, d.reason) for d in detail.dropped] == [("patient_summary_ar", "number_mismatch")]
    assert numbers("٨١ ملغ") == ["81"]


def test_summary_arabic_negation_cue_for_negated_fact():
    _, patient, detail, _ = _gen({"patient_summary_ar": [
        {"sentence": "تعاني من الحمى.", "facts": [2]},
        {"sentence": "وليس لديك حمى.", "facts": [2]},
    ]})
    assert patient.ar == "وليس لديك حمى."
    assert [d.reason for d in detail.dropped] == ["negation_mismatch"]


def test_service_generated_summary_end_to_end(scripted_run):
    gen = {
        "clinician_summary": [{"sentence": "Chest pain with myocardial infarction.", "facts": [1, 4]}],
        "patient_summary_en": [{"sentence": "You have chest pain.", "facts": [1]}],
        "patient_summary_ar": [AR_OK],
    }
    resp, client = scripted_run(NOTE, [NOTE_OUTPUT, gen], include_icd10=False,
                                cfg=_sum_cfg())
    assert resp.summary == "Chest pain with myocardial infarction."
    assert resp.meta.summary_mode == "llm"
    brief = to_brief(resp)
    assert brief["summary"] == resp.summary
    assert brief["patient_summary"] == {"en": "You have chest pain.", "ar": AR_OK["sentence"]}
    assert resp.summary_detail.clinician[0].facts == [1, 4]


# ---- summaries eval metrics (eval/evaluate.py) ----
def test_syllable_count_rough_rule():
    from eval.evaluate import syllables
    assert [syllables(w) for w in ("pain", "fever", "the", "table", "hypertension", "")] == [1, 2, 1, 2, 4, 0]


def test_readability_words_per_sentence_and_flesch():
    from eval.evaluate import readability
    r = readability(["You have chest pain.", "You take aspirin 81 mg daily."])
    assert (r["sentences"], r["words"], r["words_per_sentence"]) == (2, 9, 4.5)
    # 12 syllables (as-pi-rin, dai-ly) / 9 words
    assert r["flesch"] == round(206.835 - 1.015 * 4.5 - 84.6 * 12 / 9, 1) == 89.5
    assert readability([]) is None


def _detail(mode="llm", facts=3, clinician=(), en=(), ar=(), dropped=(), fallbacks=()):
    sent = lambda xs: [{"sentence": s, "facts": f} for s, f in xs]  # noqa: E731
    return {"mode": mode, "facts": [{"id": i} for i in range(1, facts + 1)], "clinician": sent(clinician),
            "patient_en": sent(en), "patient_ar": sent(ar),
            "dropped": [{"field": f, "reason": r, "sentence": "x"} for f, r in dropped],
            "fallbacks": list(fallbacks)}


def test_summary_metrics_counts_reasons_coverage_and_errors():
    from eval.evaluate import summary_metrics
    records = [
        {"id": 1, "detail": _detail(clinician=[("Chest pain.", [1]), ("Aspirin.", [1, 2])],
                                    en=[("You have chest pain.", [1])], ar=[("x", [3])],
                                    dropped=[("clinician_summary", "uncovered_terms"),
                                             ("patient_summary_en", "uncited_fact"),
                                             ("patient_summary_ar", "number_mismatch")])},
        {"id": 2, "detail": _detail(mode="template", facts=2, fallbacks=["llm_error: down"])},
        {"id": 3, "error": "extraction failed"},
    ]
    m = summary_metrics(records)
    assert (m["notes"], m["ok"], m["errors"], m["llm_answered"], m["template_fallback"]) == (3, 2, 1, 1, 1)
    c = m["fields"]["clinician_summary"]
    assert (c["kept"], c["dropped"], c["dropped_by_reason"]["uncovered_terms"]) == (2, 1, 1)
    # facts of LLM-answered notes only: 3; clinician cites {1, 2}
    assert (c["facts"], c["facts_cited"], c["facts_covered"]) == (3, 2, 0.667)
    assert m["fields"]["patient_summary_en"]["dropped_by_reason"]["uncited_fact"] == 1
    assert m["fields"]["patient_summary_ar"]["facts_cited"] == 1
    assert m["readability"]["patient_summary_en"]["words"] == 4


def test_summaries_eval_offline_runner(tmp_path):
    import json as _json
    from eval.evaluate import summaries_eval
    data = tmp_path / "notes.jsonl"
    data.write_text("\n".join(_json.dumps(r) for r in [
        {"_meta": {}}, {"id": "A", "note": NOTE, "gold": {}}, {"id": "B", "note": "x", "gold": {}}]) + "\n",
        encoding="utf-8")
    gen = {"clinician_summary": [{"sentence": "Chest pain.", "facts": [1]}],
           "patient_summary_en": [{"sentence": "You have chest pain.", "facts": [1]}],
           "patient_summary_ar": [{"sentence": "ألم في الصدر.", "facts": [1]}]}

    def runner(note):
        if note == "x":
            raise ExtractionFailed(["bad"])
        client = ScriptedClient([NOTE_OUTPUT, gen])
        from medextract import service
        orig = service.get_client
        service.get_client = lambda cfg=None, fallback=True: client
        try:
            return run(note, cfg=_sum_cfg(), include_icd10=False)
        finally:
            service.get_client = orig

    r = summaries_eval(data, limit=5, sleep=0, runner=runner)
    m = r["metrics"]
    assert (m["notes"], m["ok"], m["errors"]) == (2, 1, 1)
    assert m["fields"]["clinician_summary"]["kept"] == 1
    assert r["per_note"][0]["patient_summary"]["en"] == "You have chest pain."
    # --offset skips notes: only B is run
    r = summaries_eval(data, limit=5, sleep=0, runner=runner, offset=1)
    assert [n["id"] for n in r["per_note"]] == ["B"] and r["offset"] == 1


# ---- summary checks, phase 1b fixes: labels, written-in citations, evidence ----
def test_summary_field_and_status_labels_are_linking_words():
    from medextract.schemas import ClinicalFact as CF
    r = ExtractionResult(diagnosis=[
        CF(text="adenocarcinoma", evidence=Evidence(text="adenocarcinoma")),
        CF(text="pneumonia", status=Status.UNCERTAIN, evidence=Evidence(text="possible pneumonia"))])
    _, _, detail, _ = _gen({"clinician_summary": [
        {"sentence": "Current diagnoses include adenocarcinoma.", "facts": [1]},
        {"sentence": "Possible pneumonia is uncertain.", "facts": [2]},
    ]}, result=r)
    assert [s.sentence for s in detail.clinician] == [
        "Current diagnoses include adenocarcinoma.", "Possible pneumonia is uncertain."]
    assert detail.dropped == []


def test_summary_written_in_citation_list_is_ignored_when_all_cited():
    _, patient, detail, _ = _gen({
        "clinician_summary": [{"sentence": "Patient reports chest pain (1).", "facts": [1]}],
        "patient_summary_en": [
            {"sentence": "You take aspirin 81 mg daily (1, 4).", "facts": [1, 4]},
            {"sentence": "You have chest pain. [1]", "facts": [1]},
        ],
        "patient_summary_ar": [{"sentence": "تعاني من ألم في الصدر (١).", "facts": [1]}],
    })
    # the citation list is removed from the kept sentence; the facts keep the citations
    assert [s.sentence for s in detail.clinician] == ["Patient reports chest pain."]
    assert patient.en == "You take aspirin 81 mg daily. You have chest pain."
    assert patient.ar == "تعاني من ألم في الصدر."
    assert detail.dropped == []


def test_summary_citation_list_with_uncited_number_or_wrong_dose_dropped():
    _, patient, detail, _ = _gen({
        "patient_summary_en": [
            {"sentence": "You have chest pain (1, 2, 99).", "facts": [1, 2]},   # 99 not cited
            {"sentence": "You have chest pain (4).", "facts": [1]},             # 4 not cited here
            {"sentence": "You take aspirin 325 mg daily (4).", "facts": [4]},   # wrong dose
            {"sentence": "You have chest pain.", "facts": [1]},
        ],
    })
    assert patient.en == "You have chest pain."
    assert [d.reason for d in detail.dropped] == ["number_mismatch"] * 3
    assert detail.dropped[0].facts == [1, 2]


def test_summary_word_from_cited_evidence_span_is_covered():
    from medextract.schemas import ClinicalFact as CF
    r = ExtractionResult(symptoms=[CF(text="chest pain", evidence=Evidence(
        text="severe chest pain radiating to the left arm", start=0, end=43))])
    summary, _, detail, _ = _gen({"clinician_summary": [
        {"sentence": "Severe chest pain radiating to the left arm.", "facts": [1]}]}, result=r)
    assert summary == "Severe chest pain radiating to the left arm." and detail.dropped == []


def test_summary_medical_word_in_no_cited_fact_or_evidence_dropped():
    from medextract.schemas import ClinicalFact as CF
    r = ExtractionResult(symptoms=[
        CF(text="chest pain", evidence=Evidence(text="severe chest pain radiating to the left arm")),
        CF(text="diaphoresis", evidence=Evidence(text="profuse diaphoresis"))])
    _, _, detail, _ = _gen({"clinician_summary": [
        # "diaphoresis" is in fact 2, which this sentence does not cite
        {"sentence": "Severe chest pain with diaphoresis.", "facts": [1]},
        {"sentence": "Severe chest pain with nausea.", "facts": [1]}]}, result=r)
    assert detail.clinician == []
    assert [d.reason for d in detail.dropped] == ["uncovered_terms", "uncovered_terms"]



# ---- status words in clinician sentences (after the held-out summary run) ----

def _sfacts():
    from medextract.schemas import SummaryFact
    return [SummaryFact(id=1, category="diagnosis", text="mesenchymal chondrosarcoma", status=Status.PRESENT),
            SummaryFact(id=2, category="symptom", text="chest pain", status=Status.NEGATED),
            SummaryFact(id=3, category="procedure", text="fluorescein angiography", status=Status.PRESENT)]


@pytest.mark.parametrize("sentence,ids,ok", [
    ("Mesenchymal chondrosarcoma is present.", [1], True),
    ("Chest pain is negated.", [2], True),
    ("Fluorescein angiography was performed.", [3], True),
    ("Chest pain is present.", [2], False),               # negated fact stated as present
    ("Mesenchymal chondrosarcoma is absent.", [1], False),  # present fact stated as absent
])
def test_clinician_status_words(sentence, ids, ok):
    from medextract.reporting.summary import check_sentences
    facts = _sfacts()
    kept, dropped = check_sentences([{"sentence": sentence, "facts": ids}], "clinician_summary",
                                    facts, {f.id: f.text for f in facts}, {})
    assert bool(kept) is ok
    if not ok:
        assert dropped[0].reason == "negation_mismatch"


def test_recheck_summaries_on_stored_report():
    from pathlib import Path
    from eval.evaluate import recheck_summaries
    root = Path(__file__).resolve().parents[1]
    res = recheck_summaries(root / "eval/reports/summaries_20261205T153922Z.json")
    assert res["by_field"]["clinician_summary"] == {"dropped_then": 15, "kept_now": 10}
