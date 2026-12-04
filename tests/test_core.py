"""Core engine: settings, schemas, flat output and the run() pipeline."""

from pydantic import ValidationError
import pytest

from medextract.core.config import get_settings
from medextract.core.schemas import Evidence, ExtractionResult, ICD10Suggestion, MedExtractResponse, RunMeta, Status, to_brief
from medextract.core.schemas import Evidence, ExtractionResult, Status
from medextract.core.schemas import Status
from medextract.core.schemas import Status, to_brief
from medextract.core.service import run
from medextract.safety.safety import NoteValidationError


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
