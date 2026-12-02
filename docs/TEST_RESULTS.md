# MedExtract — Test Results (TC01–TC12)

Actual outputs for the cases in [TEST_CASES.md](TEST_CASES.md). Each output is
taken from the matching file in `json outputs/` and trimmed to the fields that
matter for the case.

- Model: Groq `openai/gpt-oss-20b`, prompt `final`, temperature 0.
- TC01–TC09 outputs were saved on 2026-09-15, **before** the ICD-10 RAG stage
  existed; their `icd10_codes` come from the deterministic agent. TC10 and TC11
  were produced on 2026-12-02 with ICD-10 in `rag` mode:
  `python -m medextract.cli --note "<note>" -o "json outputs/<name>.json"`.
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
| TC03 | Incoherent / mis-attributed evidence | PASS after summary fix (saved live output had a summary bug; see below) |
| TC04 | Negation handling | PASS |
| TC05 | Medication extraction | PASS |
| TC06 | Missing information | PASS |
| TC07 | Structural repair | NOT TRIGGERED LIVE (model returned valid JSON); PASS in `tests/test_repair.py` |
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
"symptoms": [{"text": "cough", "status": "present"}, {"text": "fever", "status": "present"}],
"medical_history": [{"text": "asthma", "status": "historical", "evidence": {"text": "History of asthma.", "start": 44, "end": 62}}],
"medications": [{"name": "salbutamol", "dose": null, "frequency": null, "duration": null}],
"icd10_codes": [{"source_term": "asthma", "code": "J45.998", "description": "Other asthma",
                 "confidence": 0.667, "needs_review": true,
                 "resolution_path": ["search:asthma", "validate:J45.998:ok", "accept:needs_review"]}]
```
**Result: PASS** — all four facts extracted with the right status and grounded evidence.
Note: this pre-RAG output shows the deterministic agent's weakness — it took the
top lexical hit "Other asthma" (flagged `needs_review`). The same term in TC10,
coded by RAG, got J45.909 "Unspecified asthma, uncomplicated".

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
"diagnosis": [{"text": "diabetes", "status": "negated", "evidence": {"text": "Patient denies diabetes."}}],
"medical_history": [{"text": "diabetes", "status": "family_history", "evidence": {"text": "His mother has a history of diabetes."}}],
"icd10_codes": [],
"summary": "Documented diagnoses: diabetes. History: diabetes.",
"meta": {"unsupported_dropped": 1}
```
**Result in the saved live run: PARTIAL FAIL** — the statuses were right, nothing
was coded, and the flat `/extract` diagnosis list was empty, but the **summary**
said "Documented diagnoses: diabetes. History: diabetes.", which reads as if the
patient has diabetes.

**Fixed (2026-12-02):** `pipeline/summary.py` now words each fact by its status
(denied → "Explicitly denied", relative's → "Family history", hedged →
"Possible (uncertain)"). The summary is a deterministic function of the validated
data, so applying the fixed `build_summary` to the validated facts in this same
saved output gives:
```text
Explicitly denied: diabetes. Family history: diabetes.
```
Locked by `tests/test_risk_summary.py::test_summary_negated_and_family_diagnosis_not_listed_as_patients`.
**Result: PASS** (with the fix). The JSON file above is still the original run;
TODO: re-run live after the Groq daily limit resets:
`python -m medextract.cli --note "Patient denies diabetes. His mother has a history of diabetes." -o "json outputs/TC03-Incoherent evidence.json"`
(note: the CLI writes the flat schema, while the saved file is the rich format).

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
**Result: NOT TRIGGERED LIVE** — the model returned valid JSON on the first pass,
so there was nothing to repair. The repair path is forced with malformed model
output (e.g. `"symptoms": "cough"`) in `tests/test_repair.py`, which passes. In the
labelled eval, see the repair rate in the README's Evaluation section.

## TC08 — Risk / urgency
**Input:** `Patient presents with severe abdominal pain and acute vomiting.`
**Expected:** risk indicators detected; urgency set by the deterministic rules.
**Actual** (`TC08-Risk-Urgency.json`):
```json
"risk_indicators": [{"term": "severe"}, {"term": "acute"}], "urgency": "urgent"
```
**Result: PASS** — both lexicon terms found in validated evidence; urgency `urgent`
(`high` in the flat schema).

## TC09 — ICD-10 abstention
**Input:** `Patient reports an unusual symptom with no clear documented diagnosis.`
**Expected:** no invented diagnosis or code.
**Actual** (`TC09-ICD-10 abstention.json`):
```json
"symptoms": ["unusual symptom"], "diagnosis": [], "icd10_codes": [], "meta": {"icd10_tool_calls": 0}
```
**Result: PASS** — no diagnosis was extracted, so nothing was sent for coding
(symptoms are never coded). Abstention on a diagnosis that *is* extracted but has
no fitting candidate is shown live in the README (RAG on "pneumonia":
`llm_select:none` → `abstain`) and in `tests/test_icd10_rag.py::test_null_pick_abstains`.

## TC10 — Full end-to-end
**Input:** `Patient presents with severe cough and fever for 3 days. History of asthma. Currently taking salbutamol. Follow-up in one week.`
**Expected:** complete response: extraction, summary, risk/urgency, ICD-10 where applicable.
**Actual** (`TC10-Full end-to-end.json`, flat `/extract` schema, ICD-10 `rag`):
```json
"chief_complaint": "severe cough and fever", "symptoms": ["cough", "fever"],
"medical_history": ["asthma"], "medications": [{"name": "salbutamol", "dose": null, "frequency": null, "duration": null}],
"follow_up": "Follow up in one week",
"summary": "Chief complaint: severe cough and fever. Reported symptoms: cough, fever. History: asthma. Medications: salbutamol.",
"risk_indicators": ["severe"], "urgency": "high",
"icd10_codes": [{"diagnosis": "asthma", "code": "J45.909", "description": "Unspecified asthma, uncomplicated",
                 "confidence": 0.95, "needs_review": false}]
```
**Result: PASS** — every field populated from the note. Urgency `high` comes from
the single lexicon term "severe"; that is the documented rule (documentation-based,
not a triage judgement).

## TC11 — ICD-10 RAG selection
**Input:** `Patient reports increased thirst and frequent urination. Diagnosis: type 2 diabetes mellitus with hyperglycemia. Started metformin 500 mg twice daily.`
**Expected:** the LLM picks the specific E11.65 from the retrieved candidates, not the generic E11.9.
**Actual** (`TC11-ICD-10 RAG selection.json` + `TC11-ICD-10 RAG selection.rich.json`):
```json
"diagnosis": ["type 2 diabetes mellitus with hyperglycemia"],
"icd10_codes": [{"code": "E11.65", "description": "Type 2 diabetes mellitus with hyperglycemia",
                 "confidence": 0.99, "needs_review": false,
                 "resolution_path": [
                   "mode:rag",
                   "retrieve:type 2 diabetes mellitus with hyperglycemia:1",
                   "broaden:core_term",
                   "retrieve:type 2 diabetes mellitus:5",
                   "candidates:1=E11.65 Type 2 diabetes mellitus with hyperglycemia | 2=E11.621 … with foot ulcer | 3=E11.9 … without complications | 4=E11.622 … with other skin ulcer | 5=E11.36 … with diabetic cataract",
                   "llm_select:1=E11.65 conf=0.99 reason=Exact match to diagnosis",
                   "validate:E11.65:ok", "accept"]}]
```
**Result: PASS** — E11.65 chosen over E11.9 and the other E11 codes, and re-validated.
Honest caveat: here E11.65 was also the top lexical candidate, so string matching
would have got it too. The case where the LLM's judgment changes the answer is
"hypertension" (I10 is 4th in the retrieved list; see the README ICD-10 section
and the RAG-vs-deterministic table in Evaluation).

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
