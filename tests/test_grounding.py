"""Grounding engine: schema parsing, evidence location and coherence checks."""

import pytest

from medextract.core.schemas import LLMExtraction, Status
from medextract.core.schemas import Status
from medextract.grounding.validate import StructuralError, ground, locate, parse_structural
from medextract.grounding.validate import coherence, ground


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
