"""PRIORITY 2 - assertion status must be detected and preserved through the
whole pipeline, and must never be treated as currently-present downstream.

The LLM is mocked (scripted output) so these assert the pipeline's grounding,
output shaping, risk, summary and ICD-10 handling of each status deterministically
- not the extraction model's classification, which is the model's job.
"""

from medextract.brief import to_brief
from medextract.schemas import Status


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


# --- negated / family-history must never read as a positive patient diagnosis -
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
