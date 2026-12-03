# MedExtract — Test Results (TC01–TC12)

Actual outputs for the cases in [TEST_CASES.md](TEST_CASES.md). Each output is
taken from the matching file in `json outputs/` and trimmed to the fields that
matter for the case.

- Model: Groq `qwen/qwen3.8-27b`, prompt `final`, temperature 0, ICD-10 `rag`.
- TC01–TC11 outputs were produced on 2026-12-03 with `qwen/qwen3.8-27b` (ICD-10
  selection prompt v2) through the full pipeline (`orchestrator.run`), saved in the
  rich format (statuses, evidence offsets, ICD-10 `resolution_path`, `meta`) plus
  the flat `/extract` output under `"flat"`. TC03's `"flat"` block was rebuilt from
  the same saved run after the flat `medical_history` fix (see TC03).
- TC12 is not a live run: it uses a mocked LLM so the model can be made to return
  a code outside the candidate list (`tests/test_icd10_rag.py`).
- A live run exercises the real model. Where the model behaved well and the
  failure path under test was therefore not triggered (TC02, TC07), that is stated,
  and the automated test that forces the path is named.

## Summary

| TC | Case | Result |
|---|---|---|
| TC01 | Basic extraction | PASS |
| TC02 | Unsupported fact rejection | PASS (output correct; rejection path not triggered live) |
| TC03 | Incoherent / mis-attributed evidence | PASS |
| TC04 | Negation handling | PASS |
| TC05 | Medication extraction | PASS |
| TC06 | Missing information | PASS |
| TC07 | Structural repair | NOT TRIGGERED LIVE in TC07 (valid JSON first time); triggered live in TC09; PASS in `tests/test_repair.py` |
| TC08 | Risk / urgency | PASS |
| TC09 | ICD-10 abstention | PASS |
| TC10 | Full end-to-end | PASS |
| TC11 | ICD-10 RAG selection | PASS |
| TC12 | RAG rejects code outside candidates | PASS (mocked LLM) |

---

## TC01 — Basic extraction
**Input:** `Patient reports cough and fever for 3 days. History of asthma. Currently taking salbutamol.`
**Expected:** cough, fever as symptoms; asthma as medical history; salbutamol as medication.
**Actual** (`TC01-Basic extraction.json`):
```json
"symptoms": [{"text": "cough", "status": "present", "evidence": {"text": "cough", "start": 16, "end": 21}},
             {"text": "fever", "status": "present", "evidence": {"text": "fever", "start": 26, "end": 31}}],
"medical_history": [{"text": "asthma", "status": "historical", "evidence": {"text": "History of asthma", "start": 44, "end": 61}}],
"medications": [{"name": "salbutamol", "dose": null, "frequency": null, "duration": null}],
TC01_ICD_PLACEHOLDER
```
**Result: PASS** — all four facts extracted with the right status and grounded evidence.
TC01_NOTE_PLACEHOLDER

## TC02 — Unsupported fact rejection
**Input:** `Patient reports cough and fever. No diagnosis is documented.`
**Expected:** if the LLM extracts "pneumonia", grounding rejects it.
**Actual** (`TC02-Unsupported fact rejection.json`):
```json
"symptoms": ["cough" (present), "fever" (present)], "diagnosis": [], "icd10_codes": [],
"meta": {"unsupported_dropped": 0, "incoherent_dropped": 0}
```
**Result: PASS** — no unsupported diagnosis in the output. The live model did not
attempt "pneumonia" (`unsupported_dropped: 0`), so the rejection itself was not
exercised here; it is forced with injected model output in
`tests/test_grounding_coherence.py` and `eval/grounding_eval.py` (8/8 unsupported
facts rejected).

## TC03 — Incoherent / mis-attributed evidence
**Input:** `Patient denies diabetes. His mother has a history of diabetes.`
**Expected:** diabetes is not a positive diagnosis; "denies" → negated; mother → family_history.
**Actual** (`TC03-Incoherent evidence.json`):
```json
"symptoms": [{"text": "diabetes", "status": "negated", "evidence": {"text": "Patient denies diabetes", "start": 0, "end": 23}}],
"medical_history": [{"text": "diabetes", "status": "family_history", "evidence": {"text": "His mother has a history of diabetes", "start": 25, "end": 61}}],
"icd10_codes": [],
"summary": "Explicitly denied: diabetes. Family history: diabetes.",
"flat": {"diagnosis": [], "medical_history": [], ...}
```
**Result: PASS** — nothing coded, the summary words both facts by status, and the
flat lists contain neither. (The model filed the denied diabetes under symptoms
rather than diagnosis; it is `negated` either way and excluded from the flat lists.)

Two bugs were found on this case and fixed:
- the summary used to say "Documented diagnoses: diabetes. History: diabetes."
  (`pipeline/summary.py`, now status-aware; locked by
  `tests/test_risk_summary.py::test_summary_negated_and_family_diagnosis_not_listed_as_patients`);
- the flat `medical_history` list used to include the mother's diabetes
  (`brief.py` now drops negated and family-history facts from it, as it already
  did for the other lists; locked by
  `tests/test_status.py::test_family_history_diabetes_not_a_patient_diagnosis`).

## TC04 — Negation handling
**Input:** `Patient denies chest pain, shortness of breath, and dizziness.`
**Expected:** none of the three treated as present.
**Actual** (`TC04-Negation handling.json`):
```json
"symptoms": [{"text": "chest pain", "status": "negated"}, {"text": "shortness of breath", "status": "negated"},
             {"text": "dizziness", "status": "negated"}],
"summary": "Explicitly denied: chest pain, shortness of breath, dizziness."
```
**Result: PASS** — all three negated; the summary labels them as denied.

## TC05 — Medication extraction
**Input:** `Patient is taking amoxicillin 500 mg twice daily for 7 days.`
**Expected:** amoxicillin / 500 mg / twice daily / 7 days.
**Actual** (`TC05- Medication extraction.json`):
```json
"medications": [{"name": "amoxicillin", "dose": "500 mg", "frequency": "twice daily", "duration": "7 days"}]
```
**Result: PASS** — all four fields split correctly.

## TC06 — Missing information
**Input:** `Patient presents with headache.`
**Expected:** headache in symptoms; other fields null/empty.
**Actual** (`TC06-Missing information.json`):
```json
"chief_complaint": "headache", "symptoms": ["headache"], "diagnosis": [], "medical_history": [],
"medications": [], "procedures": [], "follow_up": null, "icd10_codes": []
```
**Result: PASS** — nothing invented.

## TC07 — Structural repair
**Input:** `Patient has cough and fever.`
**Expected:** if the LLM returns an invalid structure, repair is triggered and the corrected output validates.
**Actual** (`TC07-Structural repair.json`):
```json
"symptoms": ["cough", "fever"], "meta": {"repair_attempts": 0}
```
**Result: NOT TRIGGERED LIVE here** — the model returned valid JSON on the first
pass. Repair did run live in TC09 (`repair_attempts: 1`, valid output after one
correction). The path is also forced with malformed model output (e.g.
`"symptoms": "cough"`) in `tests/test_repair.py`, which passes.

## TC08 — Risk / urgency
**Input:** `Patient presents with severe abdominal pain and acute vomiting.`
**Expected:** risk indicators detected; urgency set by the deterministic rules.
**Actual** (`TC08-Risk-Urgency.json`):
```json
"risk_indicators": [{"term": "severe", "evidence": {"text": "severe", "start": 22, "end": 28}},
                    {"term": "acute", "evidence": {"text": "acute", "start": 48, "end": 53}}],
"urgency": "urgent"
```
**Result: PASS** — both lexicon terms found in validated evidence; urgency `urgent`
(`high` in the flat schema).

## TC09 — ICD-10 abstention
**Input:** `Patient reports an unusual symptom with no clear documented diagnosis.`
**Expected:** no invented diagnosis or code.
**Actual** (`TC09-ICD-10 abstention.json`):
```json
"chief_complaint": null, "symptoms": [], "diagnosis": [], "icd10_codes": [], "summary": null,
"meta": {"repair_attempts": 1, "icd10_tool_calls": 0}
```
**Result: PASS** — no diagnosis was extracted, so nothing was sent for coding
(symptoms are never coded) and every field is empty rather than invented. The
first model output failed schema validation and was fixed by one repair call.
Abstention on a diagnosis that *is* extracted but has no fitting candidate is
covered by the labelled eval ("pneumonia": J18.9 not retrieved → abstain) and by
`tests/test_icd10_rag.py::test_null_pick_abstains`.

## TC10 — Full end-to-end
**Input:** `Patient presents with severe cough and fever for 3 days. History of asthma. Currently taking salbutamol. Follow-up in one week.`
**Expected:** complete response: extraction, summary, risk/urgency, ICD-10 where applicable.
**Actual** (`TC10-Full end-to-end.json`, `"flat"` block):
```json
"chief_complaint": "severe cough and fever", "symptoms": ["severe cough", "fever"],
"medical_history": ["asthma"], "medications": [{"name": "salbutamol", "dose": null, "frequency": null, "duration": null}],
"follow_up": "Follow-up in one week",
"summary": "Chief complaint: severe cough and fever. Reported symptoms: severe cough, fever. History: asthma. Medications: salbutamol.",
"risk_indicators": ["severe"], "urgency": "high",
"icd10_codes": [{"diagnosis": "asthma", "code": "J45.909", "description": "Unspecified asthma, uncomplicated",
                 "confidence": 0.95, "needs_review": false}]
```
**Result: PASS** — every field populated from the note. For asthma, RAG chose
J45.909 (4th of 5 candidates; the top lexical hit was J45.998 "Other asthma")
because the evidence "History of asthma" gives no type or severity. Urgency `high`
comes from the single lexicon term "severe"; that is the documented rule
(documentation-based, not a triage judgement).

TC11_PLACEHOLDER

## TC12 — RAG rejects a code outside the candidates
**Input:** mocked LLM output `{"index": 2, "code": "E11.649", "confidence": 0.97}` for
"type 2 diabetes mellitus with hyperglycemia"; candidates are E11.9, E11.65, E11.8.
**Expected:** E11.649 (never retrieved) is not emitted; the stage abstains.
**Actual** (`tests/test_icd10_rag.py::test_hallucinated_code_not_in_candidates_is_rejected`):
```text
code: null, needs_review: true
resolution_path: [..., "llm_select:2=E11.65 conf=0.97 ...", "reject:code_not_in_candidates:E11.649", "abstain"]
validate_code was never called
```
**Result: PASS** — sibling tests in the same file also pass for an out-of-range
index (7 and 0), a null pick, confidence 0.4 < 0.6, unparseable output, and a pick
that fails `validate_code`.
