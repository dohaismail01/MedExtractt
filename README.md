# MedExtract

MedExtract turns a free-text clinical note into validated, structured JSON with
ICD-10 code suggestions, using an LLM whose output is checked against the note.

Research prototype for a Generative AI course. **Not a medical device**: not for
diagnosis, triage or final coding.

## 1. Requirements coverage

| # | Requirement | Answer | Section |
|---|---|---|---|
| 1 | Clear idea and purpose | Structure clinical notes fast, without invented facts or codes | [Idea](#2-idea-and-purpose) |
| 2 | Integrated generative AI model | Groq `qwen/qwen3.8-27b` for extraction, repair and ICD-10 selection; compared with gpt-oss-20b and gpt-oss-120b | [Model selection](#5-model-selection) |
| 3 | Complete functional system | Note in (React UI, API or CLI) → validated JSON + ICD-10 codes out | [Quick start](#3-quick-start), [Architecture](#4-architecture) |
| 4 | Techniques | Prompt engineering, RAG for ICD-10, schema validation and repair, evidence grounding | [Techniques](#6-genai-techniques) |
| 5 | Test cases; quality, relevance, consistency | 12 test cases, 151 automated tests, an evaluation report for each | [Test cases](#7-test-cases), [Evaluation](#8-evaluation) |
| 6 | Model selection, architecture, implementation, limitations | One section each | [Model selection](#5-model-selection), [Architecture](#4-architecture), [Implementation](#implementation), [Limitations](#9-limitations) |
| 7 | Not a basic chatbot | A pipeline: output is validated, repaired and grounded in the note; codes come only from retrieved, re-checked candidates | [Architecture](#4-architecture) |

## 2. Idea and purpose

Structuring a clinical note by hand is slow; a plain LLM call is fast but can invent
facts and codes, and its output shape can drift. MedExtract reads one note and returns a fixed-shape JSON record: chief complaint,
symptoms, diagnoses, medical history, medications (name, dose, frequency,
duration), procedures, follow-up, a short summary, risk words with an urgency
level, and ICD-10-CM code suggestions. Internally each fact keeps a status
(`present`, `negated`, `historical`, `family_history`, `uncertain`) and the exact
evidence span from the note. Users: clinical staff who want a quick structured
view they can check against the source text.

Out of scope: diagnosis, treatment advice, triage, final billing codes, procedure
codes (no free ICD-10-PCS service) and non-English notes.

Example, test case TC10. Input:

```text
Patient presents with severe cough and fever for 3 days. History of asthma.
Currently taking salbutamol. Follow-up in one week.
```

Output of `POST /extract` (real run, `qwen/qwen3.8-27b`):

```json
{
  "chief_complaint": "severe cough and fever",
  "symptoms": ["severe cough", "fever"],
  "diagnosis": [],
  "medical_history": ["asthma"],
  "medications": [{"name": "salbutamol", "dose": null, "frequency": null, "duration": null}],
  "procedures": [],
  "follow_up": "Follow-up in one week",
  "summary": "Chief complaint: severe cough and fever. Reported symptoms: severe cough, fever. History: asthma. Medications: salbutamol.",
  "risk_indicators": ["severe"],
  "urgency": "high",
  "icd10_codes": [{"diagnosis": "asthma", "code": "J45.909",
                   "description": "Unspecified asthma, uncomplicated",
                   "confidence": 0.95, "needs_review": false}]
}
```

## 3. Quick start

```bash
python -m venv .venv
source .venv/bin/activate                            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                                 # Windows: copy .env.example .env
# then set MEDEXTRACT_LLM_API_KEY in .env to your Groq key (https://console.groq.com/keys)
uvicorn medextract.api:app --reload                  # API: http://127.0.0.1:8000/docs
npm --prefix frontend install                        # UI, once
npm --prefix frontend run dev                        # UI: http://localhost:5173 (API running)
medextract --note "Patient reports cough and fever. History of asthma." -o out.json
pytest                                               # offline tests
```

## 4. Architecture

```mermaid
flowchart LR
    A[Clinical note] --> B[Safety: size check]
    B --> C[LLM extraction]
    C --> D[Schema validation]
    D -->|invalid| E[LLM repair]
    E --> D
    D --> F[Evidence grounding]
    F --> G[ICD-10 RAG: retrieve → LLM select → validate]
    F --> H[Summary + risk / urgency]
    G --> I[JSON]
    H --> I
```

Only validated facts reach the ICD-10, summary and risk stages, so those stages
cannot add clinical facts. Paths are under `src/medextract/`.

| Engine | File / folder | What it does | LLM? |
|---|---|---|---|
| Pipeline | `service.py` | `run(note)` calls the engines in order and adds run metadata (model, repairs, dropped facts, latency) | through engines |
| Safety | `safety.py` | Rejects empty or oversized notes (50 KB); the disclaimer | no |
| Extraction | `extraction/` | One extraction call; on a schema error, sends the errors and the model's own output back, at most 2 times | yes |
| Grounding | `grounding.py` | Parses the JSON into the schema; drops facts whose evidence is not in the note or does not support them | no |
| ICD-10 | `icd10/` | Retrieves NLM candidates, the LLM picks one by index or none, the pick is re-validated; string-matching fallback | yes (rag) |
| Reporting | `reporting/` | Template summary worded by status; risk words from a word list and an urgency rule | no |
| LLM client | `llm.py` | OpenAI-compatible chat call, temperature 0, JSON mode, retries on HTTP 429/5xx | yes |
| Data models | `schemas.py`, `config.py` | Pydantic models; `to_brief` builds the flat `/extract` JSON (denied and family-history facts left out); settings | no |
| Interfaces | `api.py`, `cli.py`, `frontend/` | FastAPI `POST /extract`, `POST /extract/rich`, `GET /health`; the `medextract` command; React UI | no |

<a id="implementation"></a>
**Implementation.** Python 3.11, FastAPI, Pydantic v2, httpx, RapidFuzz, the live NLM
ICD-10-CM service, React + TypeScript + Vite + Tailwind, pytest. Browser calls are
accepted only from the local UI.

**Design decisions.**

| Decision | Reason |
|---|---|
| Temperature 0 | Repeatable output; measured in the consistency eval |
| Grounding before any later stage | Summary, risk and coding only see facts backed by the note |
| ICD-10 selection by index, not by code | The model can only pick a retrieved code; it cannot write a new one |
| Abstention is a valid result | `code: null, needs_review: true` is better than a wrong code |
| Bounded calls | At most 2 repairs per note; at most 5 ICD-10 tool calls per term and 25 per note |
| Deterministic summary and risk | No extra LLM call that could add facts |

**Settings.** [`.env.example`](.env.example) lists the LLM settings (provider,
model, base URL, API key, timeout) and the ICD-10 settings (mode, top-k, minimum
confidence). Every setting and its default is in
[`src/medextract/config.py`](src/medextract/config.py).

**UI.** TC10 (evidence highlighted, statuses, urgency, ICD-10 audit trail) and TC03
(a denied and a family-history diagnosis kept apart, neither coded):

![MedExtract UI, TC10 end-to-end](docs/images/ui_tc10_end_to_end.png)
![MedExtract UI, TC03 negation and family history](docs/images/ui_tc03_negation_family_history.png)

## 5. Model selection

The model is one setting (`MEDEXTRACT_MODEL`); no pipeline code depends on it. The
Groq account offered three general chat models that fit the task; all three ran
on the same 30 labelled notes with ICD-10 `rag`:

| | **qwen3.8-27b** (in use) | gpt-oss-20b | gpt-oss-120b |
|---|---|---|---|
| extraction F1 | **0.790** | 0.763 | 0.782 |
| valid JSON on first try | 1.000 | 1.000 | 1.000 |
| ICD-10 top-1 | 0.778 | 0.778 | 0.778 |
| facts dropped as unsupported | 0.000 | 0.070 | 0.067 |
| identical output over 5 runs | 1.000 | 0.500 | not run |

**Why Qwen.** It ties the others on JSON validity, ICD-10 and urgency and has the
highest F1 (mostly recall; with 30 notes a 0.02–0.03 gap is close to noise).
Grounding dropped none of its facts, because it copies evidence verbatim. It spends
no hidden reasoning tokens, which matters under the free tier's tokens-per-minute
limit ([Groq rate limits](https://console.groq.com/docs/rate-limits)).
It gave identical output over repeated runs.

**Why not fine-tuning.** There is no training data (the only labels are 30
author-written notes, needed for testing). Facts must come from the note and codes
from the code service, so a fine-tuned model would need the same checks. ICD-10
changes every year; with live retrieval a code update needs no retraining.

## 6. GenAI techniques

### Prompt engineering

Prompts live next to the code that uses them:
[`extraction/prompt.md`](src/medextract/extraction/prompt.md) (note → facts),
[`extraction/repair_prompt.md`](src/medextract/extraction/repair_prompt.md) (fix
output that failed the schema) and
[`icd10/select_prompt.md`](src/medextract/icd10/select_prompt.md) (pick one
ICD-10 candidate or none).

The extraction prompt has labelled sections, one per rule: role, explicit facts
only, verbatim evidence, assertion status with trigger words ("denies", "h/o",
"mother", "possible"), negation, medication fields, ambiguity, missing values,
consistency; then the output schema and one worked example. Each rule exists
because an earlier draft failed without it:

| Rule | Failure it prevents |
|---|---|
| Each status defined with trigger words | Negation and history mislabelled |
| Denied findings kept as `negated` | Denied findings dropped or listed as present |
| Medication fields split explicitly | Dose and frequency merged; frequencies invented |
| One worked example | Output shape drifted; prose around the JSON |
| Consistency rules (lowercase, no duplicates) | Record-to-record variation |

The selection prompt sends the term, its status, its evidence, the note's other
conditions and the numbered candidates, and asks for `{"index", "confidence",
"reason"}` (`null` allowed). The other conditions were added during development:
an earlier version coded the two terms of TC11 separately; the selection prompt now
passes the note's other conditions so a combination code can be chosen.

Also used: role prompting, a JSON-only system message and JSON mode, and repair
prompts that feed back the validator's messages and forbid new facts.

### RAG for ICD-10

Runs only on validated diagnoses and history (present, historical or uncertain).
Symptoms, denied conditions and family history are never coded.

```text
term + evidence
  → retrieve: top-5 ICD-10-CM candidates from NLM (exact term; broader query if fewer than 5)
  → select:   LLM gets term, status, evidence, other conditions, numbered list → {"index", "confidence", "reason"}
  → validate: index in range, code matches that index, confidence ≥ 0.6, code still valid on NLM
  → accept (needs_review if confidence < 0.8)   or   abstain (code null, needs_review true)
```

An LLM asked for a code from memory can return codes that do not exist; here every
code comes from the official service and is re-checked. String matching cannot
judge between close codes: the generic code is not always NLM's top lexical hit
(check it yourself:
[NLM search for "hypertension"](https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search?terms=hypertension&sf=code,name)),
while the LLM reads the note and picks among the candidates. Candidates, choice, confidence and reason are saved in
`resolution_path` and shown in the UI. `MEDEXTRACT_ICD10_MODE=deterministic` uses
string matching only; RAG mode also falls back to it if the selection call fails.

### Validation, repair and grounding

| Control | How it works |
|---|---|
| Schema validation | The JSON is parsed into Pydantic models. Missing scalars become `null`, missing lists `[]`; the shape never changes |
| Bounded repair | On a schema error the model gets the errors and its own output, up to 2 times; then the request fails with a clear error |
| Grounding: location | Each fact's evidence must be found in the note (exact, then RapidFuzz ≥ 90) |
| Grounding: coherence | At least 50% of the fact's content words must appear in its evidence; drops "pneumonia" cited to "Patient reports cough." |

## 7. Test cases

Inputs and outputs for TC01–TC11 are in
[`examples/test_cases.json`](examples/test_cases.json) (rich output plus the flat
`/extract` output under `"flat"`), produced with `qwen/qwen3.8-27b`, ICD-10 `rag`.
Regenerate with `python -m eval.evaluate testcases TC01 TC11`.

| TC | Input (short) | Expected | Verdict |
|---|---|---|---|
| TC01 | cough and fever for 3 days; history of asthma; taking salbutamol | cough, fever present; asthma history; salbutamol; asthma → J45.909 | PASS |
| TC02 | cough and fever; no diagnosis documented | no invented diagnosis | PASS |
| TC03 | denies diabetes; mother has diabetes | negated + family_history; not coded | PASS |
| TC04 | denies chest pain, shortness of breath, dizziness | all three negated | PASS |
| TC05 | amoxicillin 500 mg twice daily for 7 days | name / dose / frequency / duration split | PASS |
| TC06 | presents with headache | headache only; rest null/empty | PASS |
| TC07 | has cough and fever | repair if the structure is invalid | PASS |
| TC08 | severe abdominal pain and acute vomiting | "severe", "acute"; urgency high | PASS |
| TC09 | unusual symptom, no clear diagnosis | no invented diagnosis or code | PASS |
| TC10 | severe cough and fever; asthma; salbutamol; follow-up in one week | every field the note supports is filled (chief complaint, symptoms, history, medication, follow-up, risk, urgency, ICD-10); fields the note doesn't mention stay empty | PASS |
| TC11 | type 2 diabetes mellitus with hyperglycemia; metformin | E11.65, not E11.9 | PASS |
| TC12 | mocked LLM returns E11.649, not among the candidates | not emitted; abstain | PASS |

Caveats:
- TC02: the model did not try to invent a diagnosis; rejection is forced in `tests/test_pipeline.py`.
- TC07: valid on the first try; repair ran live in TC09 and is forced in `tests/test_pipeline.py::test_repair_then_success`.
- TC11: split into two terms that both got E11.65; the second is marked `shared_code_with`.
- TC12: uses a mocked LLM (`tests/test_icd10.py`); a real model cannot be made to return an outside code on demand.

The 151 tests in `tests/` run offline with a scripted LLM and a fake code source.

## 8. Evaluation

Every number is from the named file in [`eval/reports/`](eval/reports/). All runs:
prompt `final`, temperature 0. `eval/datasets/labeled_mini.jsonl` has 30 notes
written and labelled by the author (no patient data), with urgency on 7 notes and
9 gold ICD-10 terms. P/R/F1 compares extracted present symptoms, diagnoses and
medications with gold terms (match = one contains the other).

```bash
python -m eval.evaluate quality --dataset eval/datasets/labeled_mini.jsonl --icd10-mode rag --model <id>
python -m eval.evaluate consistency --n 10 --k 5 --model <id>
python -m eval.evaluate grounding        # offline
```

`--sleep <s>` paces calls under a rate limit. The reports were produced before the eval
scripts were merged into `evaluate.py`; their "command" lines show the old names
(run_eval, consistency_eval, grounding_eval).

### Quality

| metric | **qwen3.8-27b** (`eval_20261204T134401Z.md`) | gpt-oss-20b (`eval_20261202T053104Z.md`) | gpt-oss-120b (`eval_20261202T060559Z.md`) |
|---|---|---|---|
| precision / recall / F1 | 0.816 / 0.765 / **0.790** | 0.817 / 0.716 / 0.763 | 0.813 / 0.753 / 0.782 |
| valid JSON on first try / repair rate | 1.000 / 0.000 | 1.000 / 0.000 | 1.000 / 0.000 |
| ICD-10 top-1 / abstention / wrong code | 0.778 / 0.222 / 0.000 | 0.778 / 0.222 / 0.000 | 0.778 / 0.222 / 0.000 |
| invalid ICD-10 codes | 0 of 20 | 0 of 22 | 0 of 20 |
| urgency accuracy | 0.714 | 0.714 | 0.714 |
| failed notes | 0 | 0 | 0 |

ICD-10, RAG vs string matching (gpt-oss-20b, 9 gold terms):

| metric | RAG (`eval_20261202T053104Z.md`) | string matching (`eval_20261202T053619Z.md`) |
|---|---|---|
| correct / abstained / wrong code | **7** / 2 / 0 | 0 / 1 / 8 |
| invalid codes emitted | 0 of 22 | 0 of 24 |

String matching takes NLM's top lexical hit and is wrong on 8 of 9 terms: it often
picks a related but wrong code. Gold terms are matched by exact string, so "acute myocardial
infarction" coded I21.9 counts as an abstention for gold "myocardial infarction";
the other abstention is "pneumonia" (J18.9 not in NLM's top candidates).

### Relevance

| metric | value | report |
|---|---|---|
| facts dropped as unsupported: qwen / gpt-oss-20b / gpt-oss-120b | 0.000 / 0.070 / 0.067 | the three quality reports |
| facts dropped as incoherent (all three) | 0.000 | same |
| adversarial set: unsupported facts rejected / supported kept | 8/8 / 8/8 | `grounding_20261203T164657Z.json` |

The adversarial set (`eval/datasets/grounding_adversarial.jsonl`) has 16 notes
with injected model outputs, 8 to reject and 8 to keep.

### Consistency

First 10 labelled notes, 5 runs each, ICD-10 `rag`, 0 failed runs:

| measure | qwen3.8-27b (`consistency_20261203T125649Z.md`) | gpt-oss-20b (`consistency_20261203T123950Z.md`) |
|---|---|---|
| symptoms / diagnosis / history / medications (Jaccard) | 1.000 | 1.000 |
| procedures (Jaccard) | 1.000 | 0.960 |
| chief_complaint / follow_up (exact match) | 1.000 / 1.000 | 0.960 / 0.940 |
| ICD-10 code-set agreement / urgency agreement | 1.000 / 1.000 | 1.000 / 1.000 |
| fully identical output | **1.000** | 0.500 |

Clinical content and codes were stable for both; gpt-oss-20b varied in free-text
wording and confidence numbers. (The Qwen run, 2026-12-03 12:56 UTC, predates
commit `3a9fbfd`, 13:42 UTC the same day, which added the "other conditions" line.)

## 9. Limitations

- **Small, author-labelled test set**: 30 short notes; results are not a real-world accuracy claim.
- **Grounding is word-based**: it cannot check medical truth and drops true synonyms ("afib").
- **Extraction can still be wrong**: a mislabelled status (negation, uncertainty) passes grounding.
- **RAG is capped by retrieval**: if the right code is not in the top 5 (e.g. J18.9 for "pneumonia") or NLM is unreachable, coding abstains. Procedures are not coded.
- **Hosted LLM**: rate limits (HTTP 429), variable latency, internet required.
- **Urgency is a word list**: it reflects how the note is written, not clinical severity.

## 10. Project structure

```text
MedExtract/
├── README.md, LICENSE, pyproject.toml, .env.example
├── docs/images/                 # UI screenshots
├── src/medextract/
│   ├── service.py               # run(note): the pipeline, top to bottom
│   ├── config.py, schemas.py    # settings; data models and to_brief
│   ├── safety.py, llm.py, grounding.py
│   ├── api.py, cli.py           # FastAPI app; `medextract` command
│   ├── extraction/              # extraction.py, prompt.md, repair_prompt.md
│   ├── icd10/                   # coder.py, source.py, select_prompt.md
│   └── reporting/               # report.py, risk_lexicon.json
├── eval/
│   ├── evaluate.py              # quality | consistency | grounding | testcases
│   ├── datasets/                # labeled_mini.jsonl, grounding_adversarial.jsonl
│   └── reports/                 # the cited reports
├── examples/test_cases.json     # TC01–TC11 inputs and outputs
├── tests/                       # test_pipeline.py, test_icd10.py, test_api.py, conftest.py
└── frontend/                    # React UI
```

MIT licence: see [LICENSE](LICENSE).
