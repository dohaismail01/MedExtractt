# MedExtract — Test Cases

Twelve cases, each with input, expected result, actual output and verdict.

- **Saved outputs:** `examples/test_cases/TC01…TC11_*.json`, produced with Groq
  `qwen/qwen3.8-27b`, prompt `final`, temperature 0, ICD-10 `rag` (selection
  prompt v2), through the full pipeline: TC02–TC10 on 2026-12-03, TC01 and TC11
  on 2026-12-04. Each file holds the rich output (statuses, evidence offsets,
  ICD-10 `resolution_path`, `meta`) and the flat `/extract` output under `"flat"`.
  No case's ICD-10 stage fell back to string matching.
  Re-run a case with `python -m eval.regen_test_cases TC01 TC11`.
- **TC12** uses a mocked LLM, because a real model cannot be made to return a code
  outside the candidate list on demand.
- When the live model behaved well and the failure path was not triggered (TC02,
  TC07), the automated test that forces that path is named.
- ICD-10 coding needs internet (live NLM). The `tests/` suite runs offline.

## Summary

| TC | What it tests | Result | How verified |
|---|---|---|---|
| TC01 | Basic extraction | PASS | live run; `test_service_api.py`, `test_status.py` |
| TC02 | Unsupported fact rejection | PASS | live run (not triggered); forced in `test_grounding_coherence.py`, `test_adversarial.py`, `eval/grounding_eval.py` |
| TC03 | Denied and family-history diagnosis | PASS | live run; `test_status.py`, `test_risk_summary.py` |
| TC04 | Negation | PASS | live run; `test_status.py`, `test_adversarial.py` |
| TC05 | Medication fields | PASS | live run; `test_adversarial.py`, `test_service_api.py` |
| TC06 | Missing information | PASS | live run; `test_service_api.py` |
| TC07 | Schema repair | PASS | not triggered in TC07; triggered live in TC09; forced in `test_repair.py` |
| TC08 | Risk / urgency | PASS | live run; `test_risk_summary.py` |
| TC09 | ICD-10 abstention | PASS | live run; `test_icd10.py`, `test_icd10_rag.py::test_null_pick_abstains` |
| TC10 | Full end-to-end | PASS | live run; `test_e2e.py` |
| TC11 | ICD-10 RAG selection and combination code | PASS | live run; `test_icd10_rag.py` (`test_valid_pick_selects_specific_candidate`, `test_shared_combination_code_is_recorded`) |
| TC12 | RAG rejects a code outside the candidates | PASS | mocked LLM: `test_icd10_rag.py::test_hallucinated_code_not_in_candidates_is_rejected` |

---

## TC01 — Basic extraction
**Input:** `Patient reports cough and fever for 3 days. History of asthma. Currently taking salbutamol.`
**Expected:** cough and fever as symptoms, asthma as history, salbutamol as medication.
**Actual** (`TC01_basic_extraction.json`):
```json
"symptoms": [{"text": "cough", "status": "present", "evidence": {"text": "cough", "start": 16, "end": 21}},
             {"text": "fever", "status": "present", "evidence": {"text": "fever", "start": 26, "end": 31}}],
"medical_history": [{"text": "asthma", "status": "historical", "evidence": {"text": "History of asthma", "start": 44, "end": 61}}],
"medications": [{"name": "salbutamol", "dose": null, "frequency": null, "duration": null}],
"icd10_codes": [{"source_term": "asthma", "code": "J45.909", "description": "Unspecified asthma, uncomplicated",
                 "confidence": 0.95, "needs_review": false,
                 "resolution_path": ["mode:rag", "retrieve:asthma:5", "candidates:1=J45.998 … | 4=J45.909 …",
                   "llm_select:4=J45.909 conf=0.95 reason=…no details on type, severity, or exacerbation…",
                   "validate:J45.909:ok", "accept"]}]
```
**Verdict: PASS** — all four facts found, with the right status and evidence. RAG
chose J45.909 (candidate 4) over the top lexical hit J45.998 "Other asthma",
because the note gives no asthma type; string matching would have taken J45.998.

## TC02 — Unsupported fact rejection
**Input:** `Patient reports cough and fever. No diagnosis is documented.`
**Expected:** if the model extracts "pneumonia", grounding drops it.
**Actual** (`TC02_unsupported_fact_rejection.json`):
```json
"symptoms": [{"text": "cough", "status": "present"}, {"text": "fever", "status": "present"}],
"diagnosis": [], "icd10_codes": [],
"meta": {"unsupported_dropped": 0, "incoherent_dropped": 0}
```
**Verdict: PASS** — no unsupported diagnosis. The live model did not try "pneumonia",
so rejection was not exercised here. It is forced with injected model output in
`tests/test_grounding_coherence.py` and in `eval/grounding_eval.py` (8/8 rejected).

## TC03 — Denied and family-history diagnosis
**Input:** `Patient denies diabetes. His mother has a history of diabetes.`
**Expected:** diabetes is not the patient's condition: "denies" → negated, "mother" → family_history.
**Actual** (`TC03_incoherent_evidence.json`):
```json
"symptoms": [{"text": "diabetes", "status": "negated", "evidence": {"text": "Patient denies diabetes"}}],
"medical_history": [{"text": "diabetes", "status": "family_history", "evidence": {"text": "His mother has a history of diabetes"}}],
"icd10_codes": [],
"summary": "Explicitly denied: diabetes. Family history: diabetes.",
"flat": {"diagnosis": [], "medical_history": [], ...}
```
**Verdict: PASS** — nothing coded, the summary words both facts by status, and
neither appears in the flat lists. (The model put the denied diabetes under
symptoms; it is `negated` either way.) Two bugs found on this case are fixed: the
summary used to say "Documented diagnoses: diabetes", and the flat
`medical_history` used to include the mother's diabetes.

## TC04 — Negation
**Input:** `Patient denies chest pain, shortness of breath, and dizziness.`
**Expected:** none of the three is present.
**Actual** (`TC04_negation_handling.json`):
```json
"symptoms": [{"text": "chest pain", "status": "negated"}, {"text": "shortness of breath", "status": "negated"},
             {"text": "dizziness", "status": "negated"}],
"summary": "Explicitly denied: chest pain, shortness of breath, dizziness."
```
**Verdict: PASS** — all three negated and labelled as denied.

## TC05 — Medication fields
**Input:** `Patient is taking amoxicillin 500 mg twice daily for 7 days.`
**Expected:** amoxicillin / 500 mg / twice daily / 7 days.
**Actual** (`TC05_medication_extraction.json`):
```json
"medications": [{"name": "amoxicillin", "dose": "500 mg", "frequency": "twice daily", "duration": "7 days"}]
```
**Verdict: PASS** — all four fields split correctly.

## TC06 — Missing information
**Input:** `Patient presents with headache.`
**Expected:** headache as a symptom; every other field null or empty.
**Actual** (`TC06_missing_information.json`, flat):
```json
"chief_complaint": "headache", "symptoms": ["headache"], "diagnosis": [], "medical_history": [],
"medications": [], "procedures": [], "follow_up": null, "icd10_codes": []
```
**Verdict: PASS** — nothing invented.

## TC07 — Schema repair
**Input:** `Patient has cough and fever.`
**Expected:** if the model returns an invalid structure, repair runs and the corrected output validates.
**Actual** (`TC07_structural_repair.json`):
```json
"symptoms": ["cough", "fever"], "meta": {"repair_attempts": 0}
```
**Verdict: PASS** — the model returned valid JSON first time, so nothing to repair
here. Repair did run live in TC09 (`repair_attempts: 1`). The path is also forced
with malformed output (e.g. `"symptoms": "cough"`) in `tests/test_repair.py`.

## TC08 — Risk / urgency
**Input:** `Patient presents with severe abdominal pain and acute vomiting.`
**Expected:** risk words found; urgency set by the word-list rules.
**Actual** (`TC08_risk_urgency.json`):
```json
"risk_indicators": [{"term": "severe", "evidence": {"text": "severe", "start": 22, "end": 28}},
                    {"term": "acute", "evidence": {"text": "acute", "start": 48, "end": 53}}],
"urgency": "urgent"
```
**Verdict: PASS** — both words found in validated evidence; `urgent` (`high` in the flat output).

## TC09 — ICD-10 abstention
**Input:** `Patient reports an unusual symptom with no clear documented diagnosis.`
**Expected:** no invented diagnosis or code.
**Actual** (`TC09_icd10_abstention.json`):
```json
"chief_complaint": null, "symptoms": [], "diagnosis": [], "icd10_codes": [], "summary": null,
"meta": {"repair_attempts": 1, "icd10_tool_calls": 0}
```
**Verdict: PASS** — no diagnosis, so nothing was coded. The model's first output
failed schema validation and one repair call fixed it. Abstention on an extracted
diagnosis with no fitting candidate ("pneumonia") shows in the labelled eval.

## TC10 — Full end-to-end
**Input:** `Patient presents with severe cough and fever for 3 days. History of asthma. Currently taking salbutamol. Follow-up in one week.`
**Expected:** every applicable field filled: extraction, summary, risk/urgency, ICD-10.
**Actual** (`TC10_full_end_to_end.json`, flat):
```json
"chief_complaint": "severe cough and fever", "symptoms": ["severe cough", "fever"],
"medical_history": ["asthma"], "medications": [{"name": "salbutamol", "dose": null, "frequency": null, "duration": null}],
"follow_up": "Follow-up in one week",
"summary": "Chief complaint: severe cough and fever. Reported symptoms: severe cough, fever. History: asthma. Medications: salbutamol.",
"risk_indicators": ["severe"], "urgency": "high",
"icd10_codes": [{"diagnosis": "asthma", "code": "J45.909", "description": "Unspecified asthma, uncomplicated",
                 "confidence": 0.95, "needs_review": false}]
```
**Verdict: PASS** — every field filled from the note. RAG chose J45.909 (4th of 5
candidates; the top lexical hit was J45.998 "Other asthma") because "History of
asthma" gives no type or severity. `high` urgency comes from the word "severe".

## TC11 — ICD-10 RAG selection and combination code
**Input:** `Patient reports increased thirst and frequent urination. Diagnosis: type 2 diabetes mellitus with hyperglycemia. Started metformin 500 mg twice daily.`
**Expected:** E11.65 (with hyperglycemia), not E11.9. If extraction splits the
diagnosis in two, both terms resolve to E11.65 and the second is marked `shared_code_with:…`.
**Actual** (`TC11_icd10_rag_selection.json`):
```json
"diagnosis": [{"text": "type 2 diabetes mellitus", "status": "present"}, {"text": "hyperglycemia", "status": "present"}],
"medications": [{"name": "metformin", "dose": "500 mg", "frequency": "twice daily", "duration": null}],
"icd10_codes": [
  {"source_term": "type 2 diabetes mellitus", "code": "E11.65", "confidence": 1.0, "needs_review": false,
   "resolution_path": ["mode:rag", "retrieve:type 2 diabetes mellitus:5",
     "candidates:1=E11.621 … | 2=E11.65 … with hyperglycemia | 3=E11.9 … | …",
     "llm_select:2=E11.65 conf=1.00 reason=The note documents type 2 diabetes mellitus and hyperglycemia, which corresponds to the combination code E11.65.",
     "validate:E11.65:ok", "accept"]},
  {"source_term": "hyperglycemia", "code": "E11.65", "confidence": 0.95, "needs_review": false,
   "resolution_path": ["mode:rag", "retrieve:hyperglycemia:5",
     "candidates:1=R73.9 Hyperglycemia, unspecified | 2=E10.65 … | 3=E11.65 … | …",
     "llm_select:3=E11.65 conf=0.95 reason=…the combination code E11.65 is the most specific and appropriate choice.",
     "validate:E11.65:ok", "accept", "shared_code_with:type 2 diabetes mellitus"]}]
```
**Verdict: PASS** — the model split the diagnosis into two terms, and both resolved
to the combination code E11.65. For "type 2 diabetes mellitus" RAG picked E11.65
(candidate 2) over E11.9 (candidate 3). For "hyperglycemia" it picked E11.65
(candidate 3) over the top lexical hit R73.9, and the audit trail records
`shared_code_with:type 2 diabetes mellitus`. Also covered offline by
`tests/test_icd10_rag.py::test_shared_combination_code_is_recorded`.

## TC12 — RAG rejects a code outside the candidates
**Input:** mocked LLM output `{"index": 2, "code": "E11.649", "confidence": 0.97}`; candidates E11.9, E11.65, E11.8.
**Expected:** E11.649 (never retrieved) is not emitted; the stage abstains.
**Actual** (`tests/test_icd10_rag.py::test_hallucinated_code_not_in_candidates_is_rejected`):
```text
code: null, needs_review: true
resolution_path: [..., "llm_select:2=E11.65 conf=0.97 ...", "reject:code_not_in_candidates:E11.649", "abstain"]
validate_code was never called
```
**Verdict: PASS** — tests in the same file also pass for an out-of-range index
(7 and 0), a null pick, confidence 0.4, unparseable output, and a pick that fails
validation.
