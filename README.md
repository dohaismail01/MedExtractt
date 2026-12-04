# MedExtract

MedExtract turns a free-text clinical note into validated, structured JSON with
ICD-10 code suggestions, using an LLM whose output is checked against the note.

Research prototype for a Generative AI course — **not a medical device**; not for
diagnosis, triage or final coding. Full report: [docs/REPORT.md](docs/REPORT.md).

## Requirements coverage

| # | Requirement | Answer | Details |
|---|---|---|---|
| 1 | Clear idea and purpose | Structure clinical notes fast, without invented facts or codes | [§1](docs/REPORT.md#1-idea-and-purpose) |
| 2 | Integrated generative AI model | Groq `qwen/qwen3.8-27b` for extraction, repair and ICD-10 selection; compared with gpt-oss-20b and gpt-oss-120b | [§2](docs/REPORT.md#2-model-selection) |
| 3 | Complete functional system | Note in (React UI, API or CLI) → validated JSON + ICD-10 codes out | [§3](docs/REPORT.md#3-architecture), [Quick start](#quick-start) |
| 4 | Techniques | Prompt engineering, RAG for ICD-10, schema validation and repair, evidence grounding | [§5](docs/REPORT.md#5-techniques) |
| 5 | Test cases; quality, relevance, consistency | 12 test cases, 156 automated tests, evaluation reports for all three | [§6](docs/REPORT.md#6-test-cases), [§7](docs/REPORT.md#7-evaluation) |
| 6 | Model selection, architecture, implementation, limitations | Each has its own section | [§2–4](docs/REPORT.md#2-model-selection), [§8](docs/REPORT.md#8-limitations) |
| 7 | Not a basic chatbot | A pipeline: output is validated, repaired and grounded in the note; codes come only from retrieved, re-checked candidates | [§3](docs/REPORT.md#3-architecture) |

## How it works

```mermaid
flowchart LR
    A[Clinical note] --> B[LLM extraction]
    B --> C[Schema validation + evidence grounding]
    C -->|schema error| D[LLM repair]
    D --> C
    C --> E[ICD-10 RAG: retrieve → LLM select → validate]
    C --> F[Summary + risk]
    E --> G[JSON]
    F --> G
```

## Example

Input (test case TC10):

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

## Key results

| Result (qwen3.8-27b unless noted) | Value | Report (`eval/reports/`) |
|---|---|---|
| Extraction F1, 30 labelled notes | 0.790 | `eval_20261204T134401Z.md` |
| Valid JSON on first try | 100% | `eval_20261204T134401Z.md` |
| Facts dropped as unsupported | 0% | `eval_20261204T134401Z.md` |
| ICD-10 correct with RAG (9 gold terms) | 7/9 | `eval_20261204T134401Z.md` |
| ICD-10 correct, RAG vs string matching (gpt-oss-20b) | 7/9 vs 0/9 | `eval_20261202T053104Z.md`, `eval_20261202T053619Z.md` |
| Identical output over 5 runs (10 notes) | 100% | `consistency_20261203T125649Z.md` |
| Adversarial set: unsupported rejected / supported kept | 8/8 / 8/8 | `grounding_20261203T164657Z.json` |

## Quick start

```bash
python -m venv .venv && .venv\Scripts\activate     # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
copy .env.example .env                              # then set MEDEXTRACT_LLM_API_KEY
uvicorn medextract.interfaces.api:app --reload      # API: http://127.0.0.1:8000/docs
npm --prefix frontend install                       # UI, once
npm --prefix frontend run dev                       # UI: http://localhost:5173 (API running)
medextract --note "Patient reports cough and fever. History of asthma." -o out.json   # or: python -m medextract.interfaces.cli
pytest                                              # offline tests
```

## Limitations

- Accuracy is measured on 30 short author-written notes; not a real-world accuracy claim.
- Grounding is word-based: it drops true synonyms ("afib") and cannot check medical truth.
- ICD-10 RAG can only pick a code NLM retrieves (e.g. no J18.9 for "pneumonia"); procedures are not coded.
- Needs a hosted LLM and the live NLM service: rate limits, latency, internet.
- Urgency comes from risk words in the note, not clinical judgement.
- English only.

## Project structure

```text
MedExtract/
├── README.md, LICENSE, pyproject.toml, .env.example
├── docs/REPORT.md          # full report: idea, model, architecture, techniques, tests, evaluation
├── docs/images/            # UI screenshots
├── src/medextract/         # one folder per engine: core, llm, extraction, grounding, icd10, reporting, safety, interfaces
├── eval/                   # evaluation scripts, datasets/, reports/
├── examples/test_cases.json  # saved outputs for TC01–TC11
├── tests/                  # pytest suite (offline)
└── frontend/               # React UI
```

MIT licence — see [LICENSE](LICENSE).
