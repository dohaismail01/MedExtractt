# MedExtract

MedExtract turns a free-text clinical note into validated, structured JSON with
ICD-10 code suggestions, using an LLM whose output is checked against the note.

Research prototype for a Generative AI course — **not a medical device**; not for
diagnosis, triage or final coding.

---

## Project Requirements Coverage

| # | Requirement | Answer | Details |
|---|---|---|---|
| 1 | Clear idea and purpose | Structure clinical notes fast, without invented facts or codes | [REPORT §1](docs/REPORT.md#1-idea-and-purpose) |
| 2 | Integrated generative AI model | Groq `qwen/qwen3.8-27b` for extraction, repair and ICD-10 selection; compared with gpt-oss-20b and gpt-oss-120b | [REPORT §2](docs/REPORT.md#2-model-selection) |
| 3 | Complete functional system | Note in (React UI, API or CLI) → validated JSON + ICD-10 codes out | [REPORT §3](docs/REPORT.md#3-system-architecture), [Quick start](#quick-start) |
| 4 | Techniques | Prompt engineering (structured extraction prompt), RAG for ICD-10, schema repair, evidence grounding | [REPORT §5](docs/REPORT.md#5-genai-techniques) |
| 5 | Test cases; quality, relevance, consistency | 12 test cases, 155 automated tests, evaluation reports for all three | [TEST_CASES](docs/TEST_CASES.md), [EVALUATION](docs/EVALUATION.md) |
| 6 | Model selection, architecture, implementation, limitations | Each has its own section | [REPORT §2–4, §7](docs/REPORT.md) |
| 7 | Not a basic chatbot | A pipeline: LLM output is validated, repaired, grounded in the note; codes come only from retrieved, re-checked candidates | [REPORT §3](docs/REPORT.md#3-system-architecture) |

---

## What it does

**Input** (test case TC10):

```text
Patient presents with severe cough and fever for 3 days. History of asthma.
Currently taking salbutamol. Follow-up in one week.
```

**Output** (`POST /extract`, real run with `qwen/qwen3.8-27b`):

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

Missing values are `null` or `[]`; the shape never changes. `POST /extract/rich`
also returns each fact's status (present, negated, historical, family history,
uncertain), its evidence span with offsets, and the ICD-10 audit trail.

### Screenshots

The React UI showing the saved TC10 output: evidence highlighted in the note,
each fact with its status, urgency, and the ICD-10 code with its RAG audit trail.

![MedExtract UI, TC10 end-to-end](docs/images/ui_tc10_end_to_end.png)

TC03: a denied diagnosis and a family-history diagnosis are kept apart, and
neither is coded.

![MedExtract UI, TC03 negation and family history](docs/images/ui_tc03_negation_family_history.png)

---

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

- **Prompt engineering:** a structured extraction prompt (role, labelled rules,
  output schema, one worked example).
- **Structured output:** JSON mode, Pydantic schema validation, and an LLM repair
  step that gets the validation errors back (at most 2 tries).
- **Evidence grounding:** every fact must cite text found in the note, and that
  text must support the fact; otherwise the fact is dropped.
- **RAG for ICD-10:** candidates come from the official NLM ICD-10-CM service;
  the LLM picks one by number or none; the pick is re-checked.
- **Deterministic last steps:** summary and urgency are built only from validated
  facts, with no extra LLM call.

---

## Key results

| Result | Value | Report (`eval/reports/`) |
|---|---|---|
| Extraction F1 (30 labelled notes) | 0.790 | `eval_20261203T123325Z` |
| Valid JSON on first try | 100% | `eval_20261203T123325Z` |
| Facts dropped as unsupported | 0% | `eval_20261203T123325Z` |
| ICD-10 correct: RAG vs string matching (9 gold terms) | 7/9 vs 0/9 | `eval_20261204T134401Z`, `eval_20261204T135156Z` |
| Identical output over 5 runs (10 notes) | 100% | `consistency_20261203T125649Z` |
| Unsupported facts rejected / supported kept (adversarial set) | 8/8 / 8/8 | `grounding_20261203T164657Z.json` |
| Real notes, no labels (31 of 50 scored; 19 rate-limited) | 100% valid JSON, 0 invalid ICD-10 codes | `eval_20261204T151608Z` |

All other tables (model comparison, RAG vs string matching, per-field consistency):
[docs/EVALUATION.md](docs/EVALUATION.md).

---

## Quick start

```bash
git clone https://github.com/dohaismail01/MedExtract.git
cd MedExtract
python -m venv .venv
.venv\Scripts\activate                  # macOS/Linux: source .venv/bin/activate
pip install -e .
copy .env.example .env                  # macOS/Linux: cp; then set MEDEXTRACT_LLM_API_KEY
```

`.env` sets the model (`MEDEXTRACT_MODEL=qwen/qwen3.8-27b`), the Groq endpoint and
your key. Run everything from the repo root.

```bash
uvicorn medextract.api.app:app --reload        # API: http://127.0.0.1:8000/docs
npm --prefix frontend install                   # once
npm --prefix frontend run dev                   # UI: http://localhost:5173 (second terminal, API running)
python -m medextract.cli --note "Patient reports cough and fever. History of asthma." -o out.json
pytest                                          # 155 tests, offline
```

---

## Limitations

- Accuracy is measured on 30 short author-written notes; 31 real notes were checked without labels. Not a real-world accuracy claim.
- Grounding is word-based: it drops true synonyms ("afib") and cannot check medical truth.
- ICD-10 RAG can only pick a code that NLM retrieves (e.g. no J18.9 for "pneumonia"); procedures are not coded.
- Depends on a hosted LLM and the live NLM service: rate limits, latency, internet required.
- Urgency comes from risk words in the note, not clinical judgement.
- English only.

Full list: [REPORT §7](docs/REPORT.md#7-limitations).

---

## Project structure

```text
MedExtract/
├── README.md               # this summary
├── docs/
│   ├── REPORT.md           # full project report, by brief item
│   ├── TEST_CASES.md       # TC01–TC12: input, expected, actual, verdict
│   └── EVALUATION.md       # metric definitions and all results
├── src/medextract/         # Python package
│   ├── api/                # FastAPI app and routes
│   ├── pipeline/           # extract, validate + ground, repair, summary, risk
│   ├── icd10/              # ICD-10 RAG and NLM source
│   ├── llm/                # OpenAI-compatible client
│   ├── prompts/            # extraction_final, repair, icd10_select, CHANGELOG
│   └── service.py          # run(note): runs the stages in order
├── eval/                   # evaluation scripts, datasets/, reports/
├── examples/test_cases/    # saved outputs for TC01–TC11
├── tests/                  # pytest suite (offline)
├── frontend/               # React UI
├── .env.example            # all settings, one comment each
└── pyproject.toml
```

---

## Documentation

- [docs/REPORT.md](docs/REPORT.md) — idea, model selection, architecture, implementation, techniques, limitations
- [docs/TEST_CASES.md](docs/TEST_CASES.md) — the 12 test cases with actual outputs
- [docs/EVALUATION.md](docs/EVALUATION.md) — quality, relevance and consistency results
- [src/medextract/prompts/CHANGELOG.md](src/medextract/prompts/CHANGELOG.md) — prompt design notes
- [eval/README.md](eval/README.md) — evaluation commands and report index

---

## License

MIT — see [LICENSE](LICENSE). Research prototype, not a medical device.
