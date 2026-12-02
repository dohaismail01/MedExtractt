# MedExtract

> Clinical Note → Structured Medical Information + ICD-10 Candidate Codes

MedExtract turns an unstructured clinical note into a **validated, structured JSON
record** — chief complaint, symptoms, diagnoses, medical history, medications,
procedures, follow-up, a grounded summary, documentation-based risk/urgency, and
candidate ICD-10 codes. What sets it apart from a raw LLM call is **evidence
grounding and validation**: every extracted fact must be traceable to text in the
original note, and facts that can't be supported are dropped rather than trusted.

It is a **research/educational prototype** — not a diagnostic, triage, or
autonomous medical-coding tool.

---

## Project Requirements Coverage

| # | Brief requirement | Where it is satisfied |
|---|---|---|
| 1 | Clear application idea and purpose | [What MedExtract Does](#what-medextract-does), [Why MedExtract?](#why-medextract); `docs/approach.md` §1 |
| 2 | Integration of a generative AI model | Groq `openai/gpt-oss-20b` via an OpenAI-compatible adapter (`src/medextract/llm/`), used for extraction, repair and ICD-10 selection; [Model Selection](#model-selection) |
| 3 | Complete, functional system (input → output) | FastAPI `POST /extract`, `/extract/rich` (`src/medextract/api/`), React UI (`frontend/`), CLI (`src/medextract/cli.py`); [Installation & Quick Start](#installation--quick-start) |
| 4 | Appropriate techniques | **Prompt engineering:** a structured extraction prompt (role, explicit-only, verbatim evidence, status rules, worked example) plus a closed-choice ICD-10 selection prompt (`src/medextract/prompts/`, design notes in `CHANGELOG.md`). **RAG:** [ICD-10 RAG (retrieve → LLM select → validate)](#icd-10-rag-retrieve--llm-select--validate) (`src/medextract/icd10/agent.py`, `prompts/icd10_select.md`) |
| 5 | Multiple test cases; evaluation of quality, relevance, consistency | `docs/TEST_CASES.md` + `docs/TEST_RESULTS.md` (TC01–TC12); `tests/` (pytest); [Evaluation](#evaluation) → Quality / Relevance / Consistency (`eval/`, `eval/reports/`) |
| 6 | Model selection, architecture, implementation, limitations | [Model Selection](#model-selection), [How It Works](#how-it-works), [Architecture](#architecture), [Safety, Privacy & Limitations](#safety-privacy--limitations); `docs/approach.md` §3–§10 |
| 7 | Not a basic chatbot | The LLM output is never returned as-is: it is schema-validated, repaired, grounded against the note (unsupported facts dropped), and codes come only from a retrieved, re-validated candidate list. |

---

## What MedExtract Does

**Input:** one free-text clinical note.
**Output:** a fixed-shape JSON object containing:

- `chief_complaint`
- `symptoms`, `diagnosis`, `medical_history`, `procedures`
- `medications` (name, dose, frequency, duration)
- `follow_up`
- `summary` (generated only from the validated data, not the raw note)
- `risk_indicators` and `urgency` (`low` / `medium` / `high`)
- `icd10_codes` (candidate codes, or abstention)

The key idea: **the LLM output is not trusted blindly.** After extraction, each
fact's supporting text is located in the note; unsupported facts are removed and
counted. Downstream stages (summary, risk, ICD-10) read only the *validated* data.

---

## Why MedExtract?

Clinical notes are unstructured, so the useful information is hard to process
automatically. A plain LLM call can extract fields — but it can also **invent
information** and suggest **unvalidated codes**. MedExtract addresses this by:

- grounding every fact to the source note (anti-hallucination),
- validating the LLM output against a strict schema with bounded repair, and
- treating ICD-10 codes as **suggestions with confidence**, not final coding.

---

## Key Features

**Information extraction**
- Structured extraction into a fixed JSON schema
- Evidence grounding of every fact against the source note (unsupported facts dropped)
- Schema validation with bounded, automatic repair on malformed output

**AI / LLM**
- Pluggable provider architecture (swap models without touching pipeline code)
- Hosted **OpenAI-compatible** API (e.g. **Groq / GPT-OSS**) — a real
  instruction-tuned model is required (no local or offline provider)
- One structured extraction prompt (`extraction_final.md`) with documented design rationale

**ICD-10 RAG (retrieve → LLM select → validate)**
- Retrieves the top-k ICD-10-CM candidates for each validated diagnosis from the
  live NLM Clinical Table Search Service; the LLM picks one of them or none
- The pick is re-validated; out-of-range, null, low-confidence or non-candidate
  picks abstain (`code: null`, `needs_review: true`) instead of guessing
- Deterministic string-match mode kept as an option and as the fallback when the
  LLM call fails
- Online-only (no local code database); procedures (ICD-10-PCS) abstain

**Safety**
- PHI/PII redaction utility + `/redact` endpoint; raw notes never logged
- Optional API-key auth, configurable CORS, request size limit, response disclaimer

---

## How It Works

```mermaid
flowchart LR
    A[Clinical Note] --> B[Validate / Redact]
    B --> C[LLM Extraction]
    C --> D[Validate & Ground Evidence]
    D -->|structural fail| E[Repair]
    E --> D
    D --> F[Validated Clinical Data]
    F --> G[ICD-10 RAG: retrieve → LLM select → validate]
    F --> H[Grounded Summary]
    F --> I[Risk / Urgency]
    G --> J[Final JSON Response]
    H --> J
    I --> J
```

Only the **validated** data flows to the summary, risk, and ICD-10 stages — they
never see the raw note (risk matches its lexicon against validated evidence).

---

## Architecture

| Layer | What it does | Location |
|---|---|---|
| **API** | FastAPI: `POST /extract` (flat), `POST /extract/rich` (evidence+status), `GET /health`, `POST /redact` | `src/medextract/api/` |
| **Orchestration** | Wires every stage and builds run metadata | `src/medextract/orchestrator.py` |
| **Extraction** | One LLM call with a versioned prompt (temperature 0) | `src/medextract/pipeline/extract.py`, `llm/` |
| **Validation & grounding** | Parse → Pydantic → locate each fact's evidence in the note | `src/medextract/pipeline/validate.py` |
| **Repair** | Bounded re-prompt on structural failure, else fail cleanly | `src/medextract/pipeline/repair.py` |
| **Summary & risk** | Grounded summary; deterministic lexicon-based risk/urgency | `src/medextract/pipeline/{summary,risk}.py` |
| **ICD-10 RAG** | Retrieve top-k NLM candidates → LLM select (`icd10_select.md`) → validate; deterministic fallback; bounded tool calls | `src/medextract/icd10/` |
| **Safety** | Redaction, note validation, disclaimer | `src/medextract/safety.py` |
| **Output shaping** | Flatten internal model → the flat response schema | `src/medextract/brief.py` |
| **Frontend** | React UI: paste a note, see fields, meds, ICD-10, urgency, highlights | `frontend/` |

---

## Output Example

`POST /extract` returns the flat schema (evidence offsets are used internally for
grounding and are **not** included in the response):

```json
{
  "chief_complaint": "severe chest pain",
  "symptoms": ["severe chest pain", "shortness of breath", "fever"],
  "diagnosis": ["acute myocardial infarction"],
  "medical_history": ["hypertension"],
  "medications": [
    { "name": "amlodipine", "dose": "5 mg", "frequency": "daily", "duration": null }
  ],
  "procedures": [],
  "follow_up": "Follow up in 1 week",
  "summary": "Chief complaint: severe chest pain. Reported symptoms: ...",
  "risk_indicators": ["severe", "radiating"],
  "urgency": "high",
  "icd10_codes": [
    { "diagnosis": "acute myocardial infarction", "code": "I21.9",
      "description": "Acute myocardial infarction, unspecified",
      "confidence": 1.0, "needs_review": false }
  ]
}
```

Missing single values are `null`; missing lists are `[]`; the schema is identical
for every input.

---

## ICD-10 RAG (retrieve → LLM select → validate)

The ICD-10 stage runs **only on already-validated diagnosis terms** (diagnoses and
medical-history conditions that are present, historical or uncertain — never
symptoms, negated findings or family history). It cannot add clinical facts.

```text
Validated diagnosis term + evidence span
        ↓
Retrieve   top-k ICD-10-CM candidates from NLM (k = MEDEXTRACT_ICD10_TOP_K, default 5)
        ↓
Augment    prompt icd10_select.md: term, status, evidence, numbered candidates
        ↓
Generate   LLM → {"index": <int|null>, "confidence": <0-1>, "reason": "..."}
        ↓
Validate   index in range · code = candidate at index · confidence ≥ 0.6 · validate_code
        ↓
Code suggestion (needs_review if confidence < 0.8)  ──or──  Abstention (code: null)
```

Every step — the candidate list, the LLM's choice, confidence and reason, and the
validation result — is written to `resolution_path`, which `/extract/rich` and the
UI show. Example (TC11, live run):

```text
mode:rag → retrieve:type 2 diabetes mellitus with hyperglycemia:1 → broaden:core_term
→ retrieve:type 2 diabetes mellitus:5
→ candidates:1=E11.65 …with hyperglycemia | 2=E11.621 …with foot ulcer | 3=E11.9 …without complications | …
→ llm_select:1=E11.65 conf=0.99 reason=Exact match to diagnosis → validate:E11.65:ok → accept
```

**Why RAG for ICD-10.** Retrieval from an authoritative, live code source stops the
model from inventing codes: it returns an index into the retrieved list, so every
emitted code came from NLM and was re-validated. The LLM adds judgment over close
candidates that string matching misses — specificity, laterality, acuity,
with/without complications. For "History of hypertension", NLM's top lexical hits
are portal, neonatal and resistant hypertension; the LLM picks I10 (essential
hypertension) from the same list.

Settings: `MEDEXTRACT_ICD10_MODE=rag|deterministic` (default `rag`),
`MEDEXTRACT_ICD10_TOP_K` (5), `MEDEXTRACT_ICD10_MIN_CONF` (0.6). Tool calls stay
bounded (5 per term, 25 per note). `deterministic` mode is the original
string-match agent (no LLM); RAG also falls back to it if the LLM call errors. If
NLM is unreachable, coding abstains. This is **candidate coding assistance for
clinician review**, not final medical coding.

---

## Evidence Grounding

```text
LLM extraction → each fact →  ① locate evidence in the note (offsets)
                              ② check the evidence SUPPORTS the fact
                           → keep only facts that pass both
```

The system does not blindly trust the LLM, and grounding is **two steps**:

1. **Location** — the fact's `evidence` is located in the original note (exact
   match, then a `rapidfuzz` near-match fallback). Not found → dropped
   (`evidence_not_found`).
2. **Coherence** — locating the span is *necessary but not sufficient*. Evidence
   *"Patient reports cough."* is in the note, but it does not support a diagnosis
   of *"pneumonia"*. So the fact's content words must actually be covered by the
   evidence text; if they are not, the fact is **conservatively dropped**
   (`incoherent`) and counted in `incoherent_dropped`.

Together these are the honest signal of any remaining hallucination. Offsets and
status are computed internally: the **flat** `/extract` response returns the
extracted values only, while `/extract/rich` exposes the grounded evidence,
status, and ICD-10 audit trail for the UI.

> Honest limitation: lexical coverage cannot *prove* medical truth. It enforces a
> necessary condition and errs toward rejection, so genuine synonym/abbreviation
> mismatches (text "atrial fibrillation" vs evidence "afib") are dropped too.
> The grounding-robustness eval quantifies both the rejection and the recall cost.

---

## Model Selection

**Model:** Groq `openai/gpt-oss-20b` (OpenAI-compatible API, temperature 0) for
extraction, repair and ICD-10 selection. It was compared on the same 30-note
labelled set with `openai/gpt-oss-120b` (2026-12-02, ICD-10 `rag`):

| | gpt-oss-20b | gpt-oss-120b |
|---|---|---|
| precision / recall / F1 | 0.817 / 0.716 / 0.763 | 0.813 / 0.753 / 0.782 |
| schema first-pass validity | 1.000 | 1.000 |
| ICD-10 top-1 / wrong-code | 0.778 / 0.000 | 0.778 / 0.000 |
| latency p50 (ms) | 17,139 | 13,584 |

Commands: `python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode rag`
(add `--model openai/gpt-oss-120b`); reports `eval_20261202T053104Z` / `eval_20261202T060559Z`.

The two are close; the F1 gap (0.019) is about the size of 20b's own run-to-run
change (0.008) on this small set, and latency was dominated by rate-limit pacing.
20b was kept because it met the reliability bar at the lowest hosted cost, and
both models have the same listed Groq rate limits. Llama 3.3 70B and a small local
model (Qwen2.5-1.5B) were considered but not run.

**Why not fine-tuning:** there is no labelled training data (30 author-written
notes are for evaluation); facts must come from the note and codes from the code
database rather than model weights; and prompts, models and the code source can
be updated without retraining. Full comparison: `docs/approach.md` §9.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Backend | FastAPI + Uvicorn |
| Validation | Pydantic v2 |
| LLM provider | OpenAI-compatible API (Groq/GPT-OSS) — real LLM required |
| Fuzzy matching | RapidFuzz |
| ICD-10 | RAG: NLM online API retrieval + LLM selection + validation |
| HTTP client | httpx |
| Frontend | React + TypeScript + Vite + Tailwind CSS |
| Testing | Pytest |

---

## Project Structure

```text
MEDExtract/
├── src/medextract/
│   ├── api/            # FastAPI app + routes
│   ├── pipeline/       # extract, validate, repair, summary, risk
│   ├── icd10/          # NLM source, tools, RAG selection + deterministic agent
│   ├── llm/            # provider adapter: openai_compat (hosted GPT API)
│   ├── prompts/        # extraction_final.md, icd10_select.md, repair.md, summary.md + CHANGELOG
│   ├── schemas.py      # Pydantic models (single source of truth)
│   ├── brief.py        # flatten internal model → flat response schema
│   ├── safety.py       # PHI redaction, validation, disclaimer
│   ├── orchestrator.py # wires the pipeline
│   ├── config.py       # env-driven settings
│   └── cli.py          # extract a note straight to a JSON file
├── frontend/           # React + TypeScript + Vite UI
├── eval/               # run_eval, consistency_eval, grounding_eval, reports/
├── tests/              # test suite mirroring the package
├── docs/               # approach.md, TEST_CASES.md, TEST_RESULTS.md, SPEC.md
├── pyproject.toml
└── .env.example
```

---

## Installation & Quick Start

```bash
git clone <repository-url>
cd MEDExtract
python -m venv .venv
# Windows:  .venv\Scripts\activate     |  macOS/Linux:  source .venv/bin/activate
pip install -e .            # installs medextract (from src/) + dependencies
```

**Run the API** (serves `http://127.0.0.1:8000`, docs at `/docs`):

```bash
uvicorn medextract.api.app:app --reload
```

**Run the frontend** (needs the API running):

```bash
cd frontend
npm install
npm run dev                 # http://localhost:5173
```

**Extract a note to a JSON file** (CLI):

```bash
python -m medextract.cli --note "Severe chest pain. Hx hypertension." -o out.json
```

**Run tests:**

```bash
pytest
```

---

## LLM Configuration

The LLM provider is an adapter — configure it via environment variables (see
[.env.example](.env.example)). Never commit real keys. A real instruction-tuned
model is **required**; there is no offline heuristic provider. (The test suite
injects a mocked client, so `pytest` still runs with no network.)

**Groq (GPT-OSS) — OpenAI-compatible:**

```bash
MEDEXTRACT_LLM_PROVIDER=openai_compat
MEDEXTRACT_MODEL=openai/gpt-oss-20b        # or openai/gpt-oss-120b
MEDEXTRACT_LLM_BASE_URL=https://api.groq.com/openai/v1
MEDEXTRACT_LLM_API_KEY=...                 # your key
```



Other useful settings: `MEDEXTRACT_ICD10_MODE` (`rag|deterministic`, default `rag`),
`MEDEXTRACT_ICD10_TOP_K` (5), `MEDEXTRACT_ICD10_MIN_CONF` (0.6). ICD-10 coding is
online-only (NLM); there is no local backend.

---

## Evaluation

All numbers below come from runs on **2026-12-02** with Groq `openai/gpt-oss-20b`,
prompt `final`, temperature 0, ICD-10 against the live NLM service. Each table
names its command and report file. Datasets:

- `eval/datasets/labeled_mini.jsonl` — 30 short notes written by the author, with
  gold labels (symptoms, diagnoses, history, medications, urgency, 9 gold ICD-10
  terms). No real patient data. It measures agreement with the author's labels on
  controlled cases — a floor on behaviour, not a real-world accuracy claim.
- `eval/datasets/grounding_adversarial.jsonl` — 16 crafted fact/evidence pairs
  (8 unsupported, 8 supported) fed straight into the grounding gate, no LLM.

### Quality

Commands (report files in `eval/reports/`):
`python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode rag` → `eval_20261202T053104Z`
`python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode deterministic` → `eval_20261202T053619Z`

| metric | ICD-10 `rag` run | ICD-10 `deterministic` run |
|---|---|---|
| notes (failed) | 30 (0) | 30 (0) |
| extraction precision / recall / F1 | 0.817 / 0.716 / 0.763 | 0.819 / 0.728 / 0.771 |
| schema first-pass validity | 1.000 | 1.000 |
| repair rate | 0.000 | 0.000 |
| urgency accuracy | 0.714 | 0.714 |
| **ICD-10 top-1 accuracy** (9 gold terms) | **0.778** | **0.000** |
| ICD-10 abstention rate | 0.222 | 0.111 |
| ICD-10 wrong-code rate (non-null ≠ gold) | 0.000 | 0.889 |
| ICD-10 invalid-code rate (emitted codes re-checked on NLM) | 0.000 (22 codes) | 0.000 (24 codes) |
| latency p50 / p95 (ms) | 17,139 / 29,268 | 9,276 / 17,388 |

Reading:
- Extraction is the same prompt and model in both columns; the small F1
  difference (0.763 vs 0.771) is run-to-run variance, not an ICD-10 effect.
- **RAG vs deterministic.** Against live NLM, the deterministic agent took the
  top lexical hit and was wrong on 8 of 9 gold terms — e.g. "hypertension" →
  K76.6 Portal hypertension, "type 2 diabetes" → E23.2 Diabetes insipidus,
  "pneumonia" → A01.03 Typhoid pneumonia (most flagged `needs_review`, but still
  wrong codes). RAG got 7 of 9 right and abstained on the other 2 instead of
  guessing. (An earlier 0.889 top-1 figure for the deterministic agent came from
  a local code set that has since been removed; it does not apply to NLM.)
- Invalid-code rate is 0 in both modes: every emitted code was found again by an
  independent NLM lookup. Wrong-but-valid codes are the real risk, which is what
  the wrong-code row shows.
- RAG adds one LLM call per coded term, which shows in latency; p95 also includes
  rate-limit backoff.

### Relevance

Are the extracted facts grounded in the note?

| metric | value | source |
|---|---|---|
| unsupported-extraction rate (facts dropped because evidence was missing or did not support them) | 0.070 (rag run) / 0.069 (deterministic run) | `run_eval` runs above |
| incoherent-extraction rate (evidence found in the note but did not support the fact) | 0.000 / 0.000 | `run_eval` runs above |
| grounding gate: rejection of unsupported facts | 1.000 (8/8) | `python -m eval.grounding_eval` |
| grounding gate: retention of supported facts | 1.000 (8/8) | `python -m eval.grounding_eval` |
| false accepts / false rejects | 0 / 0 | `python -m eval.grounding_eval` |

About 7% of the facts the model proposes are dropped by grounding before they
reach the output; everything that is returned has evidence located in the note.
The adversarial set confirms the gate rejects in-note-but-unrelated evidence
(e.g. "pneumonia" cited to "Patient reports cough.") without dropping supported
facts. Locked by `tests/test_grounding_eval.py`.

### Consistency

Command: `python -m eval.consistency_eval --dataset eval/datasets/labeled_mini.jsonl --n 10 --k 5 --icd10-mode rag`
→ `eval/reports/consistency_20261202T055853Z.{md,json}`. Each note was run 5 times with identical settings.

| measure (mean over notes) | value |
|---|---|
| notes scored | 9 of 10 ¹ |
| symptoms — pairwise Jaccard | 0.956 |
| diagnosis / medical_history / medications / procedures — pairwise Jaccard | 1.000 / 1.000 / 1.000 / 1.000 |
| chief_complaint — pairwise exact match | 1.000 |
| follow_up — pairwise exact match | 0.933 |
| urgency agreement (same in all 5 runs) | 1.000 |
| ICD-10 code-set agreement (same codes in all 5 runs) | 0.778 (7/9 notes) |
| ICD-10 mean pairwise Jaccard | 0.911 |
| fully identical flat output in all 5 runs | 0.333 (3/9 notes) |
| identical ignoring ICD-10 confidence numbers | 0.556 (5/9 notes) |

Reading:
- Clinical content is stable: diagnoses, history, medications, procedures,
  chief complaint and urgency were identical across runs. All field-level
  variation came from one note (LM01): one run split "severe chest pain radiating
  to the left arm" into two symptoms, and the follow-up wording changed. The rest
  of the non-identical outputs differ only in LLM-reported ICD-10 confidence.
- ICD-10 varied on 2 notes. LM09 ("Suspected appendicitis"): K35.80 (acute appendicitis, unspecified) in 4 runs, K37 (unspecified appendicitis) in 1. LM04 ("Mother has
  a history of stroke"): uncoded in 4 runs, but in 1 run extraction did not mark
  the stroke as family history, so it reached coding and RAG chose Z82.3 "Family
  history of stroke" — the right concept, but the code should never have been
  requested. This is the hosted model's variance at temperature 0.

¹ LM10 was not scored: 4 of its 5 runs hit Groq's daily token cap for
gpt-oss-20b (429, tokens per day). TODO: run `python -m eval.consistency_eval --dataset eval/datasets/labeled_mini.jsonl --n 10 --k 5 --icd10-mode rag` again after the daily limit resets to get all 10 notes.

---

## Safety, Privacy & Limitations

Implemented protections:

- **PHI/PII redaction** utility and `POST /redact` endpoint
- Raw note text is **never logged** at INFO or above
- Optional **API-key authentication**, configurable **CORS**, and a request size cap
- A **disclaimer** is served at `GET /health` and shown in the UI

Limitations:

- **Lexical grounding cannot prove medical truth.** It checks that the evidence
  is in the note and that its words cover the fact. It errs toward rejection, so
  genuine synonyms and abbreviations ("afib" vs "atrial fibrillation") are dropped.
- **Small evaluation set.** The labelled set is 30 short notes written by the
  author; P/R/F1 on it is a floor on behaviour, not a real-world accuracy claim.
- **Hosted-LLM dependence.** Extraction and ICD-10 selection both call a hosted
  LLM: free-tier rate limits, latency spikes (see p95 latency), and run-to-run
  variance even at temperature 0 (in 5 repeated runs, 7 of 9 notes kept the same ICD-10 codes and 3 of 9 produced identical output; see Consistency).
- **RAG retrieval limits.** Coding depends on the online NLM service; if it is
  down, coding abstains. Retrieval caps selection: if the right code is not in the
  top-k (e.g. "pneumonia" → J18.9 is not retrieved), the LLM cannot pick it and
  the stage abstains. Procedures (ICD-10-PCS) are not coded.
- **English-only input.** Prompts, grounding and the risk lexicon assume English.
- **Not a medical device.** Risk and urgency are documentation-based (derived from
  language in the note), not a triage judgement. ICD-10 codes are suggestions for
  clinician review.

> **MedExtract is a research/educational prototype. It is not intended for
> clinical diagnosis, treatment, triage, or autonomous medical coding.**

---

## Current Status

**Implemented**
- Full pipeline: extract → validate + **two-step evidence grounding (location +
  coherence)** → bounded repair → summary + risk + ICD-10
- **ICD-10 RAG stage** (retrieve top-k NLM candidates → LLM select → validate),
  with the deterministic string-match agent as an option and fallback
- Flat `/extract` (assignment schema) **and** `/extract/rich` (status + grounded
  evidence + ICD-10 resolution paths); FastAPI API; React frontend; CLI JSON export
- React UI shows fact → status → validated evidence, full ICD-10 provenance, a
  separate "Denied / ruled out" section, and **Save JSON**
- Hosted OpenAI-compatible LLM adapter (Groq/GPT-OSS); one structured extraction
  prompt and one ICD-10 selection prompt
- Evaluation: labelled P/R/F1 (both ICD-10 modes), consistency (K repeated runs),
  grounding robustness, model comparison (20b vs 120b)
- Hermetic test suite (148 tests, no network)

**Known gaps**
- Labelled evaluation is a small, author-constructed set
- Coherence gate is lexical (conservative); drops genuine synonym/abbreviation matches
- Procedures are left uncoded (no free online ICD-10-PCS service)

**Planned**
- Larger, independently-annotated evaluation set
- An online (or licensed) ICD-10-PCS source so procedures can be coded
- `mypy --strict` clean pass

---

## Future Improvements

- Add a larger, independently-labelled evaluation subset
- Embedding-based ICD-10 retrieval to raise the retrieval ceiling for RAG selection
- Add ICD-10-PCS coding via an online or licensed PCS source

---

## Documentation

- [docs/approach.md](docs/approach.md) — design rationale, ICD-10 RAG, model selection
- [docs/TEST_CASES.md](docs/TEST_CASES.md) / [docs/TEST_RESULTS.md](docs/TEST_RESULTS.md) — TC01–TC12 and their actual outputs
- [eval/README.md](eval/README.md) — evaluation harnesses and commands
- [src/medextract/prompts/CHANGELOG.md](src/medextract/prompts/CHANGELOG.md) — the extraction and ICD-10 selection prompts and why they are built that way

---

## Disclaimer

MedExtract is a research/educational prototype. It is **not** a medical device and
must **not** be used for diagnosis, treatment, triage, or autonomous coding. All
output is for clinician review.
