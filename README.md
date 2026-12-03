# MedExtract

> Clinical note → validated structured JSON + ICD-10 candidate codes

MedExtract reads a free-text clinical note and returns a fixed-shape JSON record:
chief complaint, symptoms, diagnoses, history, medications, procedures, follow-up,
a summary, documentation-based urgency, and suggested ICD-10 codes. A plain LLM
call can invent facts and codes; MedExtract checks the LLM's output instead of
trusting it. Every fact must be backed by text found in the note, and every code
must come from the official code service.

Research/educational prototype — **not** a medical device, and not for diagnosis,
triage or final coding.

---

## Project Requirements Coverage

| # | Requirement | Where |
|---|---|---|
| 1 | Clear idea and purpose | Intro above; [What It Does](#what-it-does) |
| 2 | Generative AI model | Groq `openai/gpt-oss-20b` (extraction, repair, ICD-10 selection) — [Model Selection](#model-selection) |
| 3 | Complete system: input → output | React UI, FastAPI (`/extract`, `/extract/rich`), CLI — [Quick Start](#quick-start) |
| 4 | Prompt engineering / RAG | [Prompt Engineering](#prompt-engineering) and [ICD-10 RAG](#icd-10-rag) |
| 5 | Test cases; quality, relevance, consistency | [Test Cases](#test-cases) (TC01–TC12), [Evaluation](#evaluation), `tests/` (148 tests) |
| 6 | Model selection, architecture, implementation, limitations | [Model Selection](#model-selection), [Architecture](#architecture), [Implementation](#implementation), [Limitations](#limitations) |
| 7 | Not a basic chatbot | LLM output is schema-validated, repaired, grounded against the note, and ICD-10 codes are picked only from retrieved, re-validated candidates |

---

## What It Does

**Input:** one clinical note. **Output** (real run, TC10):

```text
Patient presents with severe cough and fever for 3 days. History of asthma.
Currently taking salbutamol. Follow-up in one week.
```

```json
{
  "chief_complaint": "severe cough and fever",
  "symptoms": ["cough", "fever"],
  "diagnosis": [],
  "medical_history": ["asthma"],
  "medications": [{"name": "salbutamol", "dose": null, "frequency": null, "duration": null}],
  "procedures": [],
  "follow_up": "Follow up in one week",
  "summary": "Chief complaint: severe cough and fever. Reported symptoms: cough, fever. History: asthma. Medications: salbutamol.",
  "risk_indicators": ["severe"],
  "urgency": "high",
  "icd10_codes": [{"diagnosis": "asthma", "code": "J45.909",
                   "description": "Unspecified asthma, uncomplicated",
                   "confidence": 0.95, "needs_review": false}]
}
```

Missing values are `null` / `[]`; the shape never changes. `POST /extract/rich`
adds each fact's status (present, negated, historical, family history, uncertain),
its evidence span with offsets, and the ICD-10 audit trail.

---

## Architecture

```mermaid
flowchart LR
    A[Clinical note] --> B[Input checks]
    B --> C[LLM extraction]
    C --> D[Schema validation]
    D -->|invalid| E[LLM repair]
    E --> D
    D --> F[Evidence grounding]
    F --> G[Validated data]
    G --> H[ICD-10 RAG: retrieve → LLM select → validate]
    G --> I[Summary]
    G --> J[Risk / urgency]
    H --> K[JSON response]
    I --> K
    J --> K
```

Only validated data reaches the ICD-10, summary and risk stages.

| Part | Location |
|---|---|
| API (FastAPI) | `src/medextract/api/` |
| Pipeline wiring | `src/medextract/orchestrator.py` |
| Extraction, validation, grounding, repair, summary, risk | `src/medextract/pipeline/` |
| ICD-10 RAG | `src/medextract/icd10/` |
| LLM adapter (OpenAI-compatible) | `src/medextract/llm/` |
| Prompts | `src/medextract/prompts/` |
| Data models (Pydantic) | `src/medextract/schemas.py` |
| React UI | `frontend/` |
| Evaluation | `eval/` |

Stack: Python 3.11, FastAPI, Pydantic v2, httpx, RapidFuzz, React + TypeScript +
Vite + Tailwind, pytest.

---

## Implementation

1. **Input checks** — empty or >50 KB notes are rejected; optional PHI redaction,
   API-key auth and CORS limits. Note text is never logged.
2. **Extraction** — one call to the LLM with the extraction prompt, temperature 0,
   JSON mode (falls back to plain mode if the provider rejects JSON mode). Rate
   limits and dropped connections are retried with backoff.
3. **Schema validation** — the JSON is checked against Pydantic models.
4. **Repair** — if validation fails, the LLM gets the errors and its own output and
   must correct it (max 2 attempts, then a clean error).
5. **Evidence grounding** — each fact's evidence must be found in the note (exact or
   fuzzy ≥ 90) **and** cover at least half of the fact's words. Facts that fail are
   dropped and counted.
6. **ICD-10 RAG** — see [below](#icd-10-rag).
7. **Summary and risk** — deterministic, from validated data only. The summary words
   each fact by its status ("Explicitly denied", "Family history", "Possible");
   urgency comes from a risk-word lexicon matched against the evidence.

All settings are environment variables (`.env.example`). Tests run offline with a
scripted LLM and a fake code source.

---

## Prompt Engineering

Prompts live in `src/medextract/prompts/` (design notes in `CHANGELOG.md`).

- **Extraction prompt** (`extraction_final.md`): role ("output is checked by
  physicians and a validator"), numbered rules (explicit facts only, verbatim
  evidence required, status with trigger words like "denies" / "mother" /
  "possible", medication field splitting, missing values, consistency), the exact
  output schema, and one worked example.
- **ICD-10 selection prompt** (`icd10_select.md`): gives the term, its evidence and
  a numbered candidate list, plus the other conditions documented in the same note
  (so it can choose a combination code such as E11.65, diabetes *with*
  hyperglycemia); the model answers with an **index** (or `null`), so it cannot name
  a code that wasn't retrieved.
- **Repair prompt** (`repair.md`): feeds back the validation errors and asks for a
  correction without new facts.

Earlier drafts of the extraction prompt mislabelled negation and history and merged
medication fields; those fixes are what the numbered rules and the example address.
Only the final version is kept.

---

## ICD-10 RAG

```text
diagnosis + evidence → retrieve top-5 codes from NLM → LLM picks an index or null
→ check index, confidence ≥ 0.6, code still valid → code  (or abstain: code null, needs_review)
```

- Runs only on validated diagnoses and history — never symptoms, denied conditions
  or family history.
- **Why RAG:** retrieval from the official NLM ICD-10-CM service stops the model
  inventing codes; the LLM adds judgment that string matching lacks. For
  "hypertension", NLM's top lexical hits are portal, neonatal and resistant
  hypertension — string matching picks the wrong one, the LLM picks I10.
- **Combination codes:** each term is coded with the note's other conditions in
  view, so "type 2 diabetes mellitus" + "hyperglycemia" both resolve to E11.65
  instead of E11.9 + R73.9; the second entry is marked `shared_code_with:…`.
- Every step (candidates, choice, reason, validation) is saved in
  `resolution_path` and shown in the UI.
- `MEDEXTRACT_ICD10_MODE=deterministic` switches to plain string matching (also the
  fallback if the LLM call fails). Procedures (ICD-10-PCS) are not coded.

Example (TC11): candidates E11.65 (with hyperglycemia), E11.621, E11.9 (without
complications), E11.622, E11.36 → LLM picks **E11.65**, confidence 0.99 → validated.

---

## Model Selection

{{MODEL_SELECTION}}

**Why not fine-tuning:** there is no labelled training data (the 30 labelled notes
are needed for testing); facts must come from the note and codes from the code
service, not from model weights; and prompts, models and codes update without
retraining. Full comparison: `docs/approach.md` §9.

---

## Evaluation

Dataset: `eval/datasets/labeled_mini.jsonl`, 30 short notes written and labelled
by the author (no patient data), including 9 gold ICD-10 terms. All runs: prompt
`final`, temperature 0, live NLM. Reports are in `eval/reports/`; details in
`eval/README.md`.

### Quality — does it extract the right things?

`python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode rag`
(and `--icd10-mode deterministic`) — 2026-12-02, gpt-oss-20b

| metric | ICD-10 RAG | ICD-10 string matching |
|---|---|---|
| precision / recall / F1 | 0.817 / 0.716 / 0.763 | 0.819 / 0.728 / 0.771 |
| valid JSON on first try | 100% | 100% |
| urgency accuracy | 0.714 | 0.714 |
| **ICD-10 correct** | **7/9** | **0/9** |
| ICD-10 abstained | 2/9 | 1/9 |
| ICD-10 wrong code | 0/9 | 8/9 |
| invalid codes emitted | 0 | 0 |

String matching against live NLM codes "type 2 diabetes" as diabetes insipidus and
"pneumonia" as typhoid pneumonia; RAG either picks the right code or abstains.

### Relevance — is everything grounded in the note?

| metric | value | command |
|---|---|---|
| facts dropped as unsupported | 7.0% | `run_eval` (above) |
| unsupported facts rejected (adversarial set) | 8/8 | `python -m eval.grounding_eval` |
| supported facts kept (adversarial set) | 8/8 | `python -m eval.grounding_eval` |

Nothing reaches the output without evidence found in the note.

### Consistency — same input, same output?

{{CONSISTENCY}}

---

## Test Cases

12 cases in `docs/TEST_CASES.md`; actual outputs and verdicts in
`docs/TEST_RESULTS.md` (saved outputs in `json outputs/`).

| TC | Case | Result |
|---|---|---|
| 01 | Basic extraction | PASS |
| 02 | Unsupported fact rejection | PASS (forced in tests) |
| 03 | Denied / family-history diagnosis | PASS after summary fix |
| 04 | Negation | PASS |
| 05 | Medication fields | PASS |
| 06 | Missing information | PASS |
| 07 | Schema repair | PASS in tests (model never failed live) |
| 08 | Risk / urgency | PASS |
| 09 | ICD-10 abstention | PASS |
| 10 | Full end-to-end | PASS |
| 11 | ICD-10 RAG picks specific code | PASS |
| 12 | RAG rejects a code not in the candidates | PASS (mocked LLM) |

---

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -e .
cp .env.example .env              # Windows cmd: copy; then set MEDEXTRACT_LLM_API_KEY (Groq key)
```

From the project folder:

```bash
uvicorn medextract.api.app:app --reload     # API on http://127.0.0.1:8000 (docs at /docs)
python -m medextract.cli --note "Severe chest pain. Hx hypertension." -o out.json
pytest                                      # 148 tests, offline
```

UI (second terminal, API running): `cd frontend`, `npm install`, `npm run dev` →
http://localhost:5173

Main settings (`.env`): `MEDEXTRACT_MODEL` (default `openai/gpt-oss-20b`),
`MEDEXTRACT_LLM_BASE_URL` (`https://api.groq.com/openai/v1`),
`MEDEXTRACT_LLM_API_KEY`, `MEDEXTRACT_ICD10_MODE` (`rag`), `MEDEXTRACT_ICD10_TOP_K`
(5), `MEDEXTRACT_ICD10_MIN_CONF` (0.6). Never commit `.env`.

---

## Limitations

- **Grounding is word-based.** It can't prove medical truth, and it rejects true
  synonyms and abbreviations ("afib" vs "atrial fibrillation").
- **Small test set.** 30 author-written notes — a floor, not a real-world accuracy claim.
- **Hosted LLM.** Free-tier rate limits (a daily token cap was hit during
  evaluation), latency spikes, and some run-to-run variation even at temperature 0.
- **RAG depends on retrieval.** If NLM is down, coding abstains; if the right code
  isn't in the top 5 (e.g. "pneumonia" → J18.9), the LLM can't pick it. Procedures
  aren't coded.
- **English only.**
- **Not a medical device.** Urgency reflects wording in the note, not triage; codes
  are suggestions for clinician review.

---

## Project Structure

```text
src/medextract/   api/  pipeline/  icd10/  llm/  prompts/  schemas.py  orchestrator.py  cli.py
frontend/         React UI
eval/             run_eval.py  consistency_eval.py  grounding_eval.py  datasets/  reports/
tests/            pytest suite (offline)
docs/             approach.md  TEST_CASES.md  TEST_RESULTS.md
json outputs/     saved test-case outputs (TC01–TC11)
```

**Next steps:** a larger independently-labelled test set, embedding-based ICD-10
retrieval, and an ICD-10-PCS source for procedures.
