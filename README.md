# MedExtract

MedExtract turns a free-text clinical note into validated, structured JSON with
ICD-10 code suggestions, using an LLM whose output is checked against the note.

Research prototype for a Generative AI course. **Not a medical device**: not for
diagnosis, triage or final coding.

## 1. Requirements coverage

| # | Requirement | Answer | Section |
|---|---|---|---|
| 1 | Clear idea and purpose | Structure clinical notes fast, without invented facts or codes | [Idea](#2-idea-and-purpose) |
| 2 | Integrated generative AI model | NVIDIA `nemotron-3.5-super-vl-120b-a12b` (thinking off) for extraction, repair and ICD-10 selection; same-model fallback on OpenRouter; compared with `gpt-oss-120b` | [Model selection](#5-model-selection) |
| 3 | Complete functional system | Note in (React UI, API or CLI) → validated JSON + ICD-10 codes out | [Quick start](#3-quick-start), [Architecture](#4-architecture) |
| 4 | Techniques | Prompt engineering, RAG for ICD-10, schema validation and repair, evidence grounding | [Techniques](#6-genai-techniques) |
| 5 | Test cases; quality, relevance, consistency | 12 test cases, 181 automated tests, an evaluation report for each measure on expert-labelled MACCROBAT case reports | [Test cases](#7-test-cases), [Evaluation](#8-evaluation) |
| 6 | Model selection, architecture, implementation, limitations | One section each; sources in [Sources](#12-sources) | [Model selection](#5-model-selection), [Architecture](#4-architecture), [Implementation](#implementation), [Limitations](#10-limitations) |
| 7 | Not a basic chatbot | A pipeline: output is validated, repaired and grounded in the note; codes come only from retrieved, re-checked candidates | [Architecture](#4-architecture) |

**Key results** (30 MACCROBAT case reports unless stated; each number is from the named report):

| measure | result | report |
|---|---|---|
| extraction, all five fields, P / R / F1 | 0.646 / 0.431 / 0.517 (gpt-oss-120b: 0.634 / 0.372 / 0.469) | `eval_20261205T130733Z.md`, `eval_20261205T135943Z.md` |
| valid JSON on first try / repair rate | 0.933 / 0.067 | `eval_20261205T130733Z.md` |
| ICD-10 on 15 gold terms: correct / abstained / wrong, RAG vs string matching | 10 / 2 / 3 vs 3 / 3 / 9; 0 invalid codes in both | `icd10_20261205T140101Z.md`, `icd10_20261205T142026Z.md` |
| grounding test: unsupported facts rejected / supported kept | 20/20 / 20/20 | `grounding_20261205T135836Z.md` |
| fully identical output over 5 runs (10 notes) | 0.100 (medications Jaccard 0.861, symptoms 0.749) | `consistency_20261205T141445Z.md` |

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

Output of `POST /extract` (real run, answered by `integrate.api.nvidia.com` ·
`nvidia/nemotron-3.5-super-vl-120b-a12b`, from [`examples/test_cases.json`](examples/test_cases.json)):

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
# then fill in the keys in .env: NVIDIA (primary, https://build.nvidia.com/settings/api-keys),
#   OpenRouter (fallback), Groq (comparison run only)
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
| Pipeline | `service.py` | `run(note)` calls the engines in order and adds run metadata (who answered, repairs, dropped facts, latency) | through engines |
| Safety | `safety.py` | Rejects empty or oversized notes (50 KB); the disclaimer | no |
| Extraction | `extraction/` | One extraction call; on a schema error, sends the errors and the model's own output back, at most 2 times | yes |
| Grounding | `grounding.py` | Parses the JSON into the schema; drops facts whose evidence is not in the note or does not support them | no |
| ICD-10 | `icd10/` | Retrieves NLM candidates, the LLM picks one by index or none, the pick is re-validated; string-matching fallback | yes (rag) |
| Reporting | `reporting/` | Template summary worded by status; risk words from a word list and an urgency rule | no |
| LLM client | `llm.py` | OpenAI-compatible chat call, temperature 0, JSON mode, extra body fields from settings, retries on a per-minute HTTP 429 / 5xx, optional fallback provider | yes |
| Data models | `schemas.py`, `config.py` | Pydantic models; `to_brief` builds the flat `/extract` JSON (denied and family-history facts left out); settings | no |
| Interfaces | `api.py`, `cli.py`, `frontend/` | FastAPI `POST /extract`, `POST /extract/rich`, `GET /health`; the `medextract` command; React UI | no |

<a id="implementation"></a>
**Implementation.** Python 3.11, FastAPI, Pydantic v2, httpx, RapidFuzz, the live
[NLM ICD-10-CM service](https://clinicaltables.nlm.nih.gov/apidoc/icd10cm/v3/doc.html), React + TypeScript + Vite + Tailwind, pytest. Browser calls are
accepted only from the local UI.

**Design decisions.**

| Decision | Reason |
|---|---|
| Temperature 0 | As repeatable as the provider allows; measured in the consistency eval (not fully repeatable on Nemotron) |
| Grounding before any later stage | Summary, risk and coding only see facts backed by the note |
| ICD-10 selection by index, not by code | The model can only pick a retrieved code; it cannot write a new one |
| Abstention is a valid result | `code: null, needs_review: true` is better than a wrong code |
| Bounded calls | At most 2 repairs per note; at most 5 ICD-10 tool calls per term and 25 per note |
| Deterministic summary and risk | No extra LLM call that could add facts |

**Settings.** [`.env.example`](.env.example) lists every LLM setting (primary
provider, its extra request body, the fallback provider, the Groq key for the
comparison run) and the ICD-10 settings (mode, top-k, minimum confidence). Every
setting and its default is in [`src/medextract/config.py`](src/medextract/config.py).

**Provider fallback.** The primary provider is NVIDIA's API
([model page](https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b)); the optional fallback
(`MEDEXTRACT_FALLBACK_BASE_URL`, `_MODEL`, `_API_KEY_ENV`, `_SAME_MODEL`) is the same
model on [OpenRouter's free tier](https://openrouter.ai/nvidia/nemotron-3.5-super-vl:free). A call moves to the fallback only after the primary
still fails its retries with HTTP 413, 429 or 5xx. A per-minute 429 is retried on the
primary first; a daily-limit 429 (the error names a daily limit or quota, or
Retry-After is an hour or more) switches at once and every later call of that client
stays on the fallback. Provider switches such as "thinking off" go in
`MEDEXTRACT_LLM_EXTRA_BODY` / `MEDEXTRACT_FALLBACK_EXTRA_BODY`; nothing is hard-coded
per provider. Each run records `answered_by` (provider, model, calls) and
`fallback_calls`; `/extract/rich` returns them, `/extract` is unchanged. In the
evaluation, the quality run switches only between notes (a note is never split across
providers): with a same-model fallback the notes are scored in one table with the
provider of each note listed; with a different model the report gives one table per
model and is marked "mixed". Consistency, ICD-10 and the comparison run always use
`--no-fallback`.

**UI.** TC10 in the React UI (evidence highlighted in the note, statuses, urgency, and
the ICD-10 audit trail: candidates, choice, confidence, reason):

![MedExtract UI, TC10 extraction](docs/images/ui_tc10_extraction.jpg)
![MedExtract UI, TC10 ICD-10 suggestion with audit trail](docs/images/ui_tc10_icd10.jpg)

## 5. Model selection

The model is one setting (`MEDEXTRACT_MODEL`); no pipeline code depends on it. Two
free-tier models ran the same 30 MACCROBAT case reports, ICD-10 `deterministic`
(string matching, so the scores compare extraction only), prompt `final`, temperature 0:

| | **Nemotron 3.5 Super** (in use) | gpt-oss-120b |
|---|---|---|
| report | `eval_20261205T130733Z.md` | `eval_20261205T135943Z.md` |
| provider · model | openrouter.ai · [`nvidia/nemotron-3.5-super-vl:free`](https://openrouter.ai/nvidia/nemotron-3.5-super-vl:free) (thinking off) | api.groq.com · [`openai/gpt-oss-120b`](https://console.groq.com/docs/model/openai/gpt-oss-120b) |
| notes scored / failed | 30 / 0 | 30 / 0 |
| symptoms P / R / F1 | 0.711 / 0.333 / **0.454** | 0.838 / 0.273 / 0.412 |
| diagnosis P / R / F1 | 0.642 / 0.423 / **0.510** | 0.652 / 0.366 / 0.469 |
| medical history P / R / F1 | 0.455 / 0.517 / 0.484 | 0.577 / 0.517 / **0.545** |
| medications P / R / F1 | 0.951 / 0.713 / **0.815** | 1.000 / 0.556 / 0.714 |
| procedures P / R / F1 | 0.347 / 0.538 / **0.422** | 0.288 / 0.615 / 0.392 |
| all fields P / R / F1 | 0.646 / 0.431 / **0.517** | 0.634 / 0.372 / 0.469 |
| valid JSON on first try / repair rate | 0.933 / 0.067 | 0.967 / 0.033 |
| facts dropped as unsupported / incoherent | 0.116 / 0.020 | 0.102 / 0.051 |

The main Nemotron run went through OpenRouter's free tier, which serves the same model
as [NVIDIA's API](https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b) (the app's primary provider since then).

**Why Nemotron.** Higher F1 on four of five fields and overall, mostly from recall:
it finds more of the labelled facts. gpt-oss-120b is more precise on symptoms,
diagnosis, history and medications and had one fewer repair, but misses more. With 30 notes
and one run per model, gaps of a few hundredths are close to noise; the recall gap on symptoms and
medications is the clearest difference. Nemotron is a reasoning model; the app runs it
with thinking off (`MEDEXTRACT_LLM_EXTRA_BODY`), so the output budget goes to the JSON
answer and not to hidden reasoning.

**Free-API limits.** NVIDIA's API allows about 40 requests per minute (evaluation runs
use `--sleep 2`); OpenRouter's free tier allows 50 requests a day, failed calls
included ([OpenRouter limits](https://openrouter.ai/docs/limits)); Groq's free tier has per-minute and daily token limits
([Groq rate limits](https://console.groq.com/docs/rate-limits)), so the comparison
ran with `--sleep 30`. These limits are why the evaluation sets are small and why the
app has a fallback provider.

**Why not fine-tuning.** There is no training data of our own (the 30 labelled case
reports are needed for testing). Facts must come from the note and codes from the code
service, so a fine-tuned model would need the same checks. ICD-10 changes every year;
with live retrieval a code update needs no retraining.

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
code comes from the [NLM Clinical Tables ICD-10-CM API](https://clinicaltables.nlm.nih.gov/apidoc/icd10cm/v3/doc.html), which serves the
[official ICD-10-CM code set](https://www.cdc.gov/nchs/icd/icd-10-cm/index.html) (CDC/NCHS), and is re-checked. String matching cannot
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
`/extract` output under `"flat"`). All eleven were answered by
`integrate.api.nvidia.com` · `nvidia/nemotron-3.5-super-vl-120b-a12b` (no fallback
call; each output's `meta.answered_by` records it), ICD-10 `rag`. Regenerate with
`python -m eval.evaluate testcases TC01 TC11 --sleep 2`.

| TC | Input (short) | Expected | Verdict |
|---|---|---|---|
| TC01 | cough and fever for 3 days; history of asthma; taking salbutamol | cough, fever present; asthma history; salbutamol; asthma → J45.909 | PASS |
| TC02 | cough and fever; no diagnosis documented | no invented diagnosis | PASS |
| TC03 | denies diabetes; mother has diabetes | negated + family_history; not coded | PARTIAL |
| TC04 | denies chest pain, shortness of breath, dizziness | all three negated | PARTIAL |
| TC05 | amoxicillin 500 mg twice daily for 7 days | name / dose / frequency / duration split | PASS |
| TC06 | presents with headache | headache only; rest null/empty | PASS |
| TC07 | has cough and fever | repair if the structure is invalid | PASS |
| TC08 | severe abdominal pain and acute vomiting | "severe", "acute"; urgency high | PASS |
| TC09 | unusual symptom, no clear diagnosis | no invented diagnosis or code | PASS |
| TC10 | severe cough and fever; asthma; salbutamol; follow-up in one week | every field the note supports is filled (chief complaint, symptoms, history, medication, follow-up, risk, urgency, ICD-10); fields the note doesn't mention stay empty | PASS |
| TC11 | type 2 diabetes mellitus with hyperglycemia; metformin | E11.65, not E11.9 | PASS |
| TC12 | mocked LLM returns E11.649, not among the candidates | not emitted; abstain | PASS |

Notes:
- TC03: the denial is kept as `negated` and nothing is coded, but the mother's diabetes is missing (no `family_history` fact), and the denied diabetes is filed under symptoms. The first output failed the schema and was repaired once.
- TC04: chest pain is kept as `negated`; shortness of breath and dizziness were removed by grounding (`evidence_not_found`), so they are missing rather than wrong. None is listed as present. One repair.
- TC02: the model did not try to invent a diagnosis; rejection is also forced in `tests/test_pipeline.py`.
- TC07: valid on the first try, so no repair here. Repair ran live in TC03, TC04 and TC05, and on 2 of 30 MACCROBAT notes (repair rate 0.067, `eval_20261205T130733Z.md`); it is forced in `tests/test_pipeline.py::test_repair_then_success`.
- TC11: one diagnosis term, coded E11.65.
- TC12: uses a mocked LLM (`tests/test_icd10.py`); a real model cannot be made to return an outside code on demand.

The 181 tests in `tests/` run offline with a scripted LLM and a fake code source.

## 8. Evaluation

Every number is from the named file in [`eval/reports/`](eval/reports/); each report
records the provider host and the model that answered. All runs: prompt `final`,
temperature 0, 0 failed notes or runs.

### Data

| set | source | size | labelled by | licence |
|---|---|---|---|---|
| [`maccrobat_30.jsonl`](eval/datasets/maccrobat_30.jsonl) | MACCROBAT2020 clinical case reports ([DOI 10.6084/m9.figshare.9764942.v2](https://doi.org/10.6084/m9.figshare.9764942.v2); annotation scheme: [Caufield et al.](https://www.medrxiv.org/content/10.1101/19009118v1)), via a [pinned HuggingFace mirror](https://huggingface.co/datasets/singh-aditya/MACCROBAT_biomedical_ner/resolve/1470ebf27c9fdf65850ceb841ccd757e4aa79aa5/MACCROBAT2020-V2.json) | 30 of 200 reports, `random.Random(42)`; after cleaning: 399 symptom, 123 diagnosis, 29 history, 108 medication and 479 procedure terms (65 in `procedures_strict`) | clinical experts (MACCROBAT annotators) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [`icd10_gold.jsonl`](eval/datasets/icd10_gold.jsonl) | 15 distinct diagnosis terms from the MACCROBAT gold above, each with the note it comes from | 15 terms | codes chosen by the author for the term as written and checked on the [NLM ICD-10-CM service](https://clinicaltables.nlm.nih.gov/apidoc/icd10cm/v3/doc.html) (2026-12-05) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) terms; [ICD-10-CM](https://www.cdc.gov/nchs/icd/icd-10-cm/index.html) public domain |
| [`grounding_maccrobat.jsonl`](eval/datasets/grounding_maccrobat.jsonl) | 10 MACCROBAT notes (`random.Random(42)`), 4 injected facts each, built by `python -m eval.evaluate build-grounding` | 40 cases: 20 to keep, 20 to reject | built by rule from the MACCROBAT gold | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [`examples/test_cases.json`](examples/test_cases.json) | short notes written by the author (no patient data) | 11 live cases (+ TC12 mocked) | the author | this repo (MIT) |

MACCROBAT labels map to gold fields as: `Sign_symptom` → symptoms, `Disease_disorder` →
diagnosis, `History` → medical history, `Medication` → medications (names only: the
data does not link doses to drugs), `Diagnostic_procedure` and `Therapeutic_procedure`
→ procedures; other labels are ignored. Terms are lowercased and deduplicated.
`python -m eval.evaluate build-maccrobat` rebuilds the file, applies these rule-based
cleaning steps in order and records them, with the counts, in the file's `_meta.cleaning`
header:

- **brackets**: strip `( ) [ ] { } ® ™`; drop terms that become empty or a duplicate (removed 0);
- **short**: drop terms shorter than 3 characters such as "ph", "ef", "be" (removed 24: 16 procedure, 5 diagnosis, 3 symptom);
- **negation**: drop terms containing no, not, without, denied, negative for, did not or ruled out as whole words (removed 15: 13 history such as "no history of smoking", 2 symptom);
- **measurement** (procedures only): drop terms containing pressure, rate, temperature, saturation, level, value, count, function, status, situation or index, or a lab-test name (fixed list in `evaluate.py`) with no procedure word (removed 180);
- **procedures_strict**: keep the cleaned procedure terms that contain a procedure word (scan, ct, mri, x-ray, ultrasound, echocardiography, ecg, ekg, biopsy, endoscopy, colonoscopy, angiography, catheterization, surgery, resection, transplant, dialysis, intubation, ventilation, excision, puncture, drainage, implantation); the procedures field is scored against this list.

The grounding set's four cases per note: a gold diagnosis and a gold symptom, each
cited to the real sentence that contains it (keep); a diagnosis from another note,
none of whose words occur in this note, cited to a real sentence (reject); a gold fact
cited to a real sentence that shares no word with it (reject).

P/R/F1 compares extracted terms with gold terms (match = one contains the other). The
per-field table scores each of the five fields against its own gold list (procedures
against `procedures_strict`); "all fields" pools the five.

```bash
python -m eval.evaluate quality --dataset eval/datasets/maccrobat_30.jsonl --icd10-mode deterministic --sleep 2
python -m eval.evaluate quality ... --model openai/gpt-oss-120b --base-url https://api.groq.com/openai/v1 \
    --api-key-env MEDEXTRACT_GROQ_API_KEY --no-fallback --sleep 30           # comparison
python -m eval.evaluate quality ... --resume eval/reports/runs/eval_<ts>.jsonl [--only ID,ID]
python -m eval.evaluate icd10 --mode rag --no-fallback --sleep 2             # or --mode deterministic (no LLM)
python -m eval.evaluate consistency --n 10 --k 5 --icd10-mode deterministic --no-fallback --sleep 2
python -m eval.evaluate grounding                                            # offline
python -m eval.evaluate errors --run eval/reports/runs/eval_<ts>.jsonl       # offline
```

`--sleep <s>` paces calls under a rate limit. `--resume` takes the per-note records of
an earlier run, re-runs only its failed notes (or the `--only` ids) and writes one
merged report; `--limit N` scores the first N notes. Per-note records are kept
locally in `eval/reports/runs/` (not committed).

### Quality

Extraction, Nemotron (`eval_20261205T130733Z.md`, openrouter.ai ·
`nvidia/nemotron-3.5-super-vl:free`, 30 notes):

| field | precision | recall | F1 | tp | fp | fn |
|---|---|---|---|---|---|---|
| symptoms | 0.711 | 0.333 | 0.454 | 133 | 54 | 266 |
| diagnosis | 0.642 | 0.423 | 0.510 | 52 | 29 | 71 |
| medical_history | 0.455 | 0.517 | 0.484 | 15 | 18 | 14 |
| medications | 0.951 | 0.713 | 0.815 | 77 | 4 | 31 |
| procedures_strict | 0.347 | 0.538 | 0.422 | 35 | 66 | 30 |
| **all fields** | **0.646** | **0.431** | **0.517** | | | |

Valid JSON on the first try 0.933, repair rate 0.067, 0 invalid ICD-10 codes among 28
checked. The comparison with gpt-oss-120b on Groq (`eval_20261205T135943Z.md`, same
30 notes, same metrics) is in [Model selection](#5-model-selection).

ICD-10 on the 15 gold terms, coded directly (no extraction):

| metric | RAG (`icd10_20261205T140101Z.md`, integrate.api.nvidia.com · Nemotron) | string matching (`icd10_20261205T142026Z.md`, no LLM) |
|---|---|---|
| correct / abstained / wrong code | **10** / 2 / 3 | 3 / 3 / 9 |
| invalid codes emitted | 0 | 0 |

String matching takes NLM's top lexical hit and often lands on a related but wrong
code (pneumonia → A01.03, coronary artery disease → E74.03). RAG's three wrong codes
are a more specific sibling of the unspecified gold code (heart failure I50.89 for
I50.9, osteoporosis M81.8 for M81.0, gastritis K29.60 for K29.70); it abstained on
pneumonia and deep vein thrombosis.

### Relevance

| metric | value | report |
|---|---|---|
| facts dropped as unsupported (evidence not in the note) | 0.116 | `eval_20261205T130733Z.md` |
| facts dropped as incoherent (evidence does not support the fact) | 0.020 | same |
| grounding test: unsupported facts rejected / supported facts kept | 20/20 / 20/20 (all four case kinds 10/10) | `grounding_20261205T135836Z.md` |

The grounding test needs no LLM: it feeds the injected facts straight into the
grounding step.

### Consistency

First 10 MACCROBAT notes, 5 runs each, integrate.api.nvidia.com · Nemotron, ICD-10
`deterministic`, no fallback, 0 failed runs (`consistency_20261205T141445Z.md`):

| measure | value |
|---|---|
| symptoms / diagnosis / history (pairwise Jaccard) | 0.749 / 0.718 / 0.606 |
| medications / procedures (pairwise Jaccard) | 0.861 / 0.839 |
| chief_complaint / follow_up (pairwise exact match) | 0.900 / 0.830 |
| ICD-10 code-set agreement / urgency agreement | 0.400 / 0.800 |
| fully identical output | 0.100 |

Only 1 of 10 notes gave 5 identical outputs. A logged request to NVIDIA confirmed the
settings: `temperature: 0`, `chat_template_kwargs: {"enable_thinking": false}`, and the
reply carried no reasoning field, no `<think>` text and 0 reasoning tokens. The
endpoint still varies with temperature 0 and thinking off. Optional `MEDEXTRACT_LLM_TOP_P` and `MEDEXTRACT_LLM_SEED` are sent only when
set; they are unset for every reported run.

### Error analysis

`python -m eval.evaluate errors` sorts every missed and extra term of the main run
by rules (first match wins; rules in the report). From
`errors_20261205T135931Z.md` (run `eval_20261205T130733Z`):

| category | missed (false negatives) | extra (false positives) |
|---|---|---|
| abbreviation | 13 | 3 |
| span size | 21 | 19 |
| mentioned but not about the patient | 128 | 0 |
| gold-label noise | 21 | 0 |
| genuinely missed | 229 | 0 |
| other | 0 | 149 |
| **total** | **412** | **171** |

"Dropped by grounding" could not be counted: this run did not record the dropped
facts (later runs do), so those errors fall in the other categories.

The biggest cause is genuinely missed facts: 229 of 412 missed gold terms occur
verbatim in the note, 150 of them symptoms; the model lists the main findings of a
long case report, not every mention. Next, 128 missed terms sit in negated,
family-history or differential sentences, which MACCROBAT tags but MedExtract
deliberately leaves out.

## 9. Future work

- Generated summaries (English and Arabic) from the grounded facts, checked against them.
- ICD-10 query rewriting (synonyms, abbreviations) so the right code reaches the top-5 candidates.
- Self-correction: a second pass that asks the model what it missed, then grounds the additions.
- Chunking long notes so each part gets the model's full attention.

## 10. Limitations

- **Small test sets**: 30 expert-labelled case reports, 15 ICD-10 terms and 11 short test notes; results are not a general accuracy claim.
- **MACCROBAT tags mentions, not patient facts**: a ruled-out disease is still tagged `Disease_disorder`, which lowers recall for a system that leaves denied findings out.
- **MACCROBAT spans are minimal**: in "complained of pain in the …" only "pain" is the symptom (the body part is a separate label), so a short gold term matches any longer extracted term that contains it. The cleaning rules are keyword-based and can miss or over-drop terms.
- **Case reports are not clinic notes**: they are longer and more formal than everyday notes, and list many tests and values that a clinic note would not.
- **ICD-10 tested on 15 terms** whose gold codes were chosen by the author (checked on NLM, not by a professional coder).
- **Urgency is not measured** for accuracy: there is no urgency gold; it is a word list that reflects how the note is written, not clinical severity.
- **Not fully repeatable**: see [Consistency](#consistency).
- **A single quality run is one sample**: each model ran the 30 notes once; because the output varies between runs, the per-field numbers and the model comparison could shift on a re-run.
- **Grounding is word-based**: it cannot check medical truth, drops true synonyms ("afib"), and can drop a fact whose evidence the model quoted inexactly (TC04).
- **Extraction can still be wrong**: a mislabelled status (negation, uncertainty) passes grounding.
- **RAG is capped by retrieval**: if the right code is not in the top 5 or NLM is unreachable, coding abstains. Procedures are not coded.
- **Free APIs are for prototyping**: rate limits, variable latency, internet required; free tiers may log prompts and may change terms or models. Use only public or test data, never real patient notes.

## 11. Project structure

```text
MedExtract/
├── README.md, LICENSE, pyproject.toml, .env.example
├── docs/images/                 # UI screenshots (TC10)
├── src/medextract/
│   ├── service.py               # run(note): the pipeline, top to bottom
│   ├── config.py, schemas.py    # settings (primary + fallback provider); data models and to_brief
│   ├── safety.py, llm.py, grounding.py
│   ├── api.py, cli.py           # FastAPI app; `medextract` command
│   ├── extraction/              # extraction.py, prompt.md, repair_prompt.md
│   ├── icd10/                   # coder.py, source.py, select_prompt.md
│   └── reporting/               # report.py, risk_lexicon.json
├── eval/
│   ├── evaluate.py              # quality | consistency | icd10 | grounding | errors | testcases | build-maccrobat | build-grounding
│   ├── datasets/                # maccrobat_30.jsonl, icd10_gold.jsonl, grounding_maccrobat.jsonl
│   └── reports/                 # the cited reports (per-note records in runs/, not committed)
├── examples/test_cases.json     # TC01–TC11 inputs and outputs
├── tests/                       # test_pipeline.py, test_icd10.py, test_api.py, conftest.py
└── frontend/                    # React UI
```

## 12. Sources

| source | used for |
|---|---|
| [MACCROBAT2020 dataset](https://doi.org/10.6084/m9.figshare.9764942.v2) (figshare) | the 30 expert-labelled case reports and their gold terms |
| [Caufield et al., ACROBAT annotation scheme](https://www.medrxiv.org/content/10.1101/19009118v1) (medRxiv) | what the MACCROBAT labels mean and how mentions are tagged |
| [Pinned HuggingFace mirror of MACCROBAT2020](https://huggingface.co/datasets/singh-aditya/MACCROBAT_biomedical_ner/resolve/1470ebf27c9fdf65850ceb841ccd757e4aa79aa5/MACCROBAT2020-V2.json) | the file `build-maccrobat` downloads |
| [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | licence of MACCROBAT and of the datasets built from it |
| [NLM Clinical Tables ICD-10-CM API](https://clinicaltables.nlm.nih.gov/apidoc/icd10cm/v3/doc.html) | ICD-10 candidate retrieval (RAG), code checks, the string-matching mode |
| [ICD-10-CM, CDC/NCHS](https://www.cdc.gov/nchs/icd/icd-10-cm/index.html) | the official code set behind the gold codes |
| [Nemotron 3.5 Super VL on NVIDIA](https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b) | the primary model and provider |
| [NVIDIA API keys](https://build.nvidia.com/settings/api-keys) | the primary provider's key (Quick start) |
| [Nemotron 3.5 Super VL (free) on OpenRouter](https://openrouter.ai/nvidia/nemotron-3.5-super-vl:free) | the fallback provider and the main quality run |
| [OpenRouter limits](https://openrouter.ai/docs/limits) | the free tier's daily request limit |
| [Groq rate limits](https://console.groq.com/docs/rate-limits) | pacing of the comparison run (`--sleep 30`) |
| [gpt-oss-120b on Groq](https://console.groq.com/docs/model/openai/gpt-oss-120b) | the comparison model |

MIT licence: see [LICENSE](LICENSE).
