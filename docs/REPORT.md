# MedExtract — Project Report

Clinical note → validated structured JSON + ICD-10 code suggestions.
Research prototype, not a medical device.

Contents: [1 Idea](#1-idea-and-purpose) · [2 Model selection](#2-model-selection) ·
[3 Architecture](#3-architecture) · [4 Implementation](#4-implementation) ·
[5 Techniques](#5-techniques) · [6 Test cases](#6-test-cases) ·
[7 Evaluation](#7-evaluation) · [8 Limitations](#8-limitations) · [9 Future work](#9-future-work)

## 1. Idea and purpose

**Problem.** Turning a free-text clinical note into structured data by hand is
slow. A plain LLM call is fast but can invent facts and codes, and its output
shape can drift.

**What MedExtract does.** It reads one note and returns a fixed-shape JSON record:
chief complaint, symptoms, diagnoses, medical history, medications (name, dose,
frequency, duration), procedures, follow-up, a short summary, risk words with an
urgency level, and ICD-10-CM code suggestions. Each fact keeps a status
(`present`, `negated`, `historical`, `family_history`, `uncertain`) and the exact
evidence span from the note. Target users: clinicians and clinical staff who want
a quick structured view of a note that they can check against the source text.

**Out of scope.** Diagnosis, treatment advice and triage (urgency only reflects
risk words such as "severe"); final billing codes (codes are suggestions for
review); procedure codes (no free ICD-10-PCS service); notes not in English.

## 2. Model selection

**In use:** Groq `qwen/qwen3.8-27b` through an OpenAI-compatible adapter,
temperature 0, for extraction, repair and ICD-10 candidate selection. The model
is one setting (`MEDEXTRACT_MODEL`); no pipeline code depends on it.

**Candidates.** On 2026-12-03 the Groq account offered three general chat models
that fit the task: `openai/gpt-oss-20b`, `openai/gpt-oss-120b` and
`qwen/qwen3.8-27b` (Llama 3.3 70B was no longer served; the other listed models
were speech models, safety classifiers or a 4K-context Arabic model). All three
ran on the same 30 labelled notes; results are in [§7](#quality).

**Why Qwen.**
- It ties the others on JSON validity, ICD-10 and urgency, and has the highest
  F1 (mostly recall). With 30 notes, a 0.02–0.03 F1 gap is close to noise.
- Grounding dropped none of its facts: its evidence was always copied verbatim.
- It spends no hidden reasoning tokens, which matters under the free tier's
  8K tokens/minute limit.
- It gave identical output over 5 repeated runs of 10 notes; gpt-oss-20b varied
  in wording and confidence numbers.

**Why not fine-tuning.** There is no training data (the only labels are 30
author-written notes, needed for testing). Facts must come from the note and
codes from the code service, not from model weights, so a fine-tuned model would
need the same checks. ICD-10 changes every year; with live retrieval a code
update needs no retraining. A small local model (e.g. Qwen2.5-1.5B) was considered
and not run: slow without a GPU and likely weaker at a long schema with status rules.

## 3. Architecture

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

Only validated data reaches the ICD-10, summary and risk stages, so those stages
cannot add clinical facts. Paths below are relative to `src/medextract/`.

| Component | Location | What it does |
|---|---|---|
| API | `interfaces/api.py` | FastAPI: `POST /extract` (flat JSON), `POST /extract/rich` (statuses, evidence offsets, ICD-10 audit trail), `POST /redact`, `GET /health`. |
| CLI | `interfaces/cli.py` | Runs one note from the command line and writes the flat JSON. |
| Pipeline runner | `core/service.py` | `run()`, which runs the engines in order and adds run metadata (model, prompt version, repairs, dropped facts, latency). |
| Validation and grounding | `grounding/validate.py`, `core/schemas.py` | Checks the JSON against Pydantic models, then checks every fact against the note ([5.3](#53-validation-repair-and-grounding)). |
| Extraction and repair | `extraction/extract.py`, `extraction/repair.py` | One extraction call; on a schema error, sends the errors and the model's own output back for correction. At most 2 attempts. |
| ICD-10 RAG | `icd10/` | `source.py` searches NLM; `coder.py` lets the LLM pick one candidate or none and re-validates it ([5.2](#52-rag-for-icd-10)). |
| Summary and risk | `reporting/summary.py`, `reporting/risk.py` | Deterministic. The summary is a template worded by status. Risk matches a word list (`reporting/risk_lexicon.json`) against validated evidence. |
| Flat output | `core/schemas.py` (`to_brief`) | Turns the rich result into the flat JSON of `/extract`. Denied and family-history facts are left out, because the flat format has no status field. |
| LLM client | `llm/client.py` | OpenAI-compatible chat call: JSON mode with a plain-mode fallback, retries on HTTP 429/5xx. |
| Safety | `safety/safety.py`, `interfaces/api.py` | Rejects empty or oversized input (50 KB), optional identifier masking, optional API key; browsers may call the API only from the local UI. Note text is never logged. |
| Frontend | `frontend/` (repo root) | React UI: paste a note, see facts by status with highlighted evidence, medications, urgency and ICD-10 codes with their audit trail. |

## 4. Implementation

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| API | FastAPI, Uvicorn |
| Data models | Pydantic v2, pydantic-settings |
| LLM access | httpx to an OpenAI-compatible endpoint (Groq) |
| Fuzzy matching | RapidFuzz |
| ICD-10 source | NLM Clinical Table Search Service (ICD-10-CM, live) |
| Frontend | React, TypeScript, Vite, Tailwind |
| Tests | pytest (offline: scripted LLM, fake code source) |

**Key design decisions.**

| Decision | Reason |
|---|---|
| Temperature 0 | Repeatable output; measured in the consistency eval. |
| Grounding before any later stage | Summary, risk and coding only see facts backed by the note. |
| ICD-10 selection by index, not by code | The model can only pick a retrieved code; it cannot write a new one. |
| Abstention is a valid result | `code: null, needs_review: true` is better than a wrong code. |
| Bounded calls | At most 2 repairs per note; at most 5 ICD-10 tool calls per term and 25 per note; one selection call per term. |
| Deterministic summary and risk | No extra LLM call that could add facts. |

**Settings.** [`.env.example`](../.env.example) lists the LLM settings (provider,
model, base URL, API key, timeout), the ICD-10 settings (mode, top-k, minimum
confidence) and a few optional ones. Every setting and its default is in
[`src/medextract/core/config.py`](../src/medextract/core/config.py); each can be
overridden by its environment variable.

**UI.** TC10 (evidence highlighted, statuses, urgency, ICD-10 audit trail) and TC03
(a denied and a family-history diagnosis kept apart, neither coded):

![MedExtract UI, TC10 end-to-end](images/ui_tc10_end_to_end.png)
![MedExtract UI, TC03 negation and family history](images/ui_tc03_negation_family_history.png)

## 5. Techniques

### 5.1 Prompt engineering

Prompts live next to the code that uses them:
[`extraction/prompt.md`](../src/medextract/extraction/prompt.md) (note → facts),
[`extraction/repair_prompt.md`](../src/medextract/extraction/repair_prompt.md) (fix
output that failed the schema) and
[`icd10/select_prompt.md`](../src/medextract/icd10/select_prompt.md) (pick one
ICD-10 candidate or none).

**Extraction prompt.** Labelled sections, one per rule: role, explicit facts only,
verbatim evidence, assertion status with trigger words ("denies", "h/o",
"mother", "possible"), negation, medication fields, ambiguity, missing values,
consistency and scope; then the output schema and one worked example. It was
written iteratively; each rule exists because an earlier draft failed without it:

| Rule | Failure it prevents |
|---|---|
| Each status defined with trigger words | Negation and history mislabelled |
| Denied findings kept as `negated` | Denied findings dropped or listed as present |
| Medication fields split explicitly | Dose and frequency merged; frequencies invented |
| One worked example | Output shape drifted; prose around the JSON |
| Consistency rules (lowercase, no duplicates) | Record-to-record variation |

**ICD-10 selection prompt.** v1 (2026-12-02) sends the term, its status, its
evidence span and the numbered top-k candidates, and asks for
`{"index", "confidence", "reason"}`, with `null` allowed; the most specific
candidate the evidence supports wins. v2 (2026-12-03, in use) also sends the
note's other condition terms and asks the model to prefer a combination code that
names one of them. Reason: TC11 ("type 2 diabetes mellitus with hyperglycemia")
was coded E11.9 + R73.9 although E11.65 was in both candidate lists.

Other techniques: role prompting (output "checked by physicians and an automated
validator"); output schema plus a one-shot example, a JSON-only system message and
JSON mode; closed-choice selection for ICD-10; error-driven repair that feeds back
the validator's messages and the model's own output and forbids new facts.

### 5.2 RAG for ICD-10

Runs only on validated diagnoses and history with status present, historical or
uncertain. Symptoms, denied conditions and family history are never coded.

```text
term + evidence
  → retrieve: top-5 ICD-10-CM candidates from NLM (exact term; broader query if fewer than 5)
  → select:   LLM gets term, status, evidence, other conditions in the note, numbered list
              → {"index", "confidence", "reason"}
  → validate: index in range, code matches that index, confidence ≥ 0.6, code still valid on NLM
  → accept (needs_review if confidence < 0.8)   or   abstain (code null, needs_review true)
```

- **Why RAG.** An LLM asked for a code from memory can return codes that do not
  exist or are close but wrong; here every code comes from the official service
  and is re-checked. Plain string matching cannot judge between close codes: for
  "hypertension", NLM's top lexical hits are portal, neonatal and resistant
  hypertension; string matching picks one of those, while the LLM picks I10.
- **Combination codes.** "type 2 diabetes mellitus" + "hyperglycemia" both
  resolve to E11.65; the second entry's audit trail ends with `shared_code_with:<term>`.
- **Audit trail.** Candidates, choice, confidence, reason and validation are saved
  in `resolution_path` and shown in the UI.
- **Fallback.** `MEDEXTRACT_ICD10_MODE=deterministic` uses string matching only
  (no LLM). RAG mode also falls back to it if the selection call fails.

### 5.3 Validation, repair and grounding

| Control | How it works |
|---|---|
| Schema validation | The model's JSON is parsed into Pydantic models. Missing scalars become `null`, missing lists `[]`; the shape never changes. |
| Bounded repair | On a schema error the model gets the error messages and its own output, up to 2 times. Then the request fails with a clear error instead of returning a half-valid object. |
| Grounding — location | Each fact's evidence span must be found in the note (exact match, then RapidFuzz ≥ 90). |
| Grounding — coherence | At least 50% of the fact's content words must appear in that evidence. This drops "pneumonia" cited to "Patient reports cough." |
| Counting | Dropped facts are counted (`unsupported_dropped`, `incoherent_dropped`). |

## 6. Test cases

Outputs for TC01–TC11 are in [`examples/test_cases.json`](../examples/test_cases.json)
(input, rich output and the flat `/extract` output under `"flat"`). They were
produced with `qwen/qwen3.8-27b`, temperature 0, ICD-10 `rag` (selection prompt
v2): TC02–TC10 on 2026-12-03, TC01 and TC11 on 2026-12-04. No case fell back to
string matching. TC12 uses a mocked LLM, because a real model cannot be made to
return a code outside the candidate list on demand. Re-run cases with
`python -m eval.regen_test_cases TC01 TC11`.

| TC | Input (short) | Expected | Actual | Verdict |
|---|---|---|---|---|
| TC01 | cough and fever for 3 days; history of asthma; taking salbutamol | cough, fever present; asthma history; salbutamol | all four found with status and evidence; asthma → J45.909 (candidate 4, over top lexical hit J45.998) | PASS |
| TC02 | cough and fever; no diagnosis documented | no invented diagnosis | no diagnosis; 0 facts dropped (model did not try one; rejection forced in `test_grounding.py`) | PASS |
| TC03 | denies diabetes; mother has diabetes | negated + family_history; not coded | diabetes `negated` and `family_history`; no codes; absent from flat lists | PASS |
| TC04 | denies chest pain, shortness of breath, dizziness | none present | all three `negated`; summary "Explicitly denied: …" | PASS |
| TC05 | amoxicillin 500 mg twice daily for 7 days | four fields split | amoxicillin / 500 mg / twice daily / 7 days | PASS |
| TC06 | presents with headache | headache only; rest null/empty | headache; every other field null or `[]` | PASS |
| TC07 | has cough and fever | repair if structure invalid | valid first time (`repair_attempts: 0`); repair ran live in TC09 and is forced in `test_extraction.py` | PASS |
| TC08 | severe abdominal pain and acute vomiting | risk words; urgency by rule | "severe", "acute" found; urgency `urgent` (`high` in flat) | PASS |
| TC09 | unusual symptom, no clear diagnosis | no invented diagnosis or code | nothing extracted or coded; one repair call fixed the first output | PASS |
| TC10 | severe cough and fever; asthma; salbutamol; follow-up in one week | every field filled | all fields filled; asthma → J45.909; urgency `high` from "severe" | PASS |
| TC11 | type 2 diabetes mellitus with hyperglycemia; metformin 500 mg twice daily | E11.65, not E11.9 | split into two terms, both → E11.65; second marked `shared_code_with:type 2 diabetes mellitus` | PASS |
| TC12 | mocked LLM returns code E11.649, not among candidates | not emitted; abstain | `code: null`, `reject:code_not_in_candidates`; validate never called (`test_icd10.py`) | PASS |

The `tests/` suite (156 tests, one file per engine) runs offline with a scripted LLM and a fake code
source; it forces the paths live runs did not trigger (TC02, TC07).

## 7. Evaluation

All runs use prompt `final` and temperature 0. Every number below is from the
named file in [`eval/reports/`](../eval/reports/). Commands (repo root; they call
the LLM in `.env`, except the grounding eval):

- `python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode rag|deterministic --model <id>`
- `python -m eval.consistency_eval --dataset eval/datasets/labeled_mini.jsonl --n 10 --k 5 --icd10-mode rag --model <id>`
- `python -m eval.grounding_eval` (offline)

`--sleep <s>` paces calls under a rate limit. Per-note outputs go to
`eval/reports/runs/` (not tracked).

**Datasets.** `labeled_mini.jsonl`: 30 notes written and labelled by the author
(no patient data) with gold symptoms, diagnoses, history and medications, urgency
on 7 notes and 9 gold ICD-10 terms. `grounding_adversarial.jsonl`: 16 cases, each
a note plus an injected model output, 8 to reject and 8 to keep.

**Metrics.** P/R/F1: extracted present symptoms, diagnoses and medications vs
gold terms (match = one term contains the other). ICD-10 scores use the 9 gold
terms; invalid codes are emitted codes an independent NLM lookup cannot find.
Consistency: pairwise Jaccard for lists, exact match for text fields.

### Quality

Model comparison, 30 labelled notes, ICD-10 `rag`:

| metric | **qwen3.8-27b** (`eval_20261204T134401Z`) | gpt-oss-20b (`eval_20261202T053104Z`) | gpt-oss-120b (`eval_20261202T060559Z`) |
|---|---|---|---|
| precision / recall / F1 | 0.816 / 0.765 / **0.790** | 0.817 / 0.716 / 0.763 | 0.813 / 0.753 / 0.782 |
| valid JSON on first try / repair rate | 1.000 / 0.000 | 1.000 / 0.000 | 1.000 / 0.000 |
| ICD-10 top-1 / abstention / wrong code | 0.778 / 0.222 / 0.000 | 0.778 / 0.222 / 0.000 | 0.778 / 0.222 / 0.000 |
| invalid ICD-10 codes | 0 of 20 | 0 of 22 | 0 of 20 |
| urgency accuracy | 0.714 | 0.714 | 0.714 |
| failed notes | 0 | 0 | 0 |

ICD-10, RAG vs string matching (gpt-oss-20b, 30 notes, 9 gold terms):

| metric | RAG (`eval_20261202T053104Z`) | string matching (`eval_20261202T053619Z`) |
|---|---|---|
| correct / abstained / wrong code | **7** / 2 / 0 | 0 / 1 / 8 |
| invalid codes emitted | 0 of 22 | 0 of 24 |
| extraction F1 | 0.763 | 0.771 |

String matching takes NLM's top lexical hit and is wrong on 8 of 9 terms (e.g.
"hypertension" → K76.6 portal hypertension, "type 2 diabetes" → E23.2 diabetes
insipidus). RAG picks the right code or abstains. The ICD-10 stage runs after
extraction, so the F1 difference is run-to-run variation, not an effect of the mode.

### Relevance

| metric | value | source |
|---|---|---|
| facts dropped as unsupported: qwen3.8-27b / gpt-oss-20b / gpt-oss-120b | 0.000 / 0.070 / 0.067 | the three model-comparison reports |
| facts dropped as incoherent (all three) | 0.000 | same |
| adversarial set: unsupported facts rejected | 8/8 | `grounding_20261203T164657Z.json` |
| adversarial set: supported facts kept | 8/8 | `grounding_20261203T164657Z.json` |

Nothing reaches the output without evidence found in the note. Qwen copied its
evidence so every span was found; the gpt-oss models had about 7% of facts dropped.

### Consistency

First 10 labelled notes, 5 runs each, ICD-10 `rag`, 0 failed runs:

| measure | qwen3.8-27b (`consistency_20261203T125649Z`) | gpt-oss-20b (`consistency_20261203T123950Z`) |
|---|---|---|
| symptoms / diagnosis / history / medications (Jaccard) | 1.000 | 1.000 |
| procedures (Jaccard) | 1.000 | 0.960 |
| chief_complaint / follow_up (exact match) | 1.000 / 1.000 | 0.960 / 0.940 |
| ICD-10 code-set agreement / urgency agreement | 1.000 / 1.000 | 1.000 / 1.000 |
| fully identical output | **1.000** | 0.500 (0.700 ignoring ICD-10 confidence) |

Clinical content and codes were stable for both models; gpt-oss-20b varied in the
wording of free-text fields and in confidence numbers. The Qwen run used ICD-10
selection prompt v1.

**Caveats.** 30 notes: F1 differences of 0.02–0.03 are close to noise. Gold
ICD-10 terms are matched by exact string, so "acute myocardial infarction" coded
I21.9 (the gold code) counts as an abstention for gold "myocardial infarction";
the other abstention is "pneumonia" (J18.9 not in NLM's top candidates). Runs used
Groq's free tier (8K tokens/minute), so latency is not compared.

## 8. Limitations

- **Small, author-labelled test set.** 30 short notes written for this project;
  results are a floor, not a real-world accuracy claim.
- **Grounding is word-based.** It cannot check medical truth, and it drops true
  synonyms and abbreviations ("afib" for "atrial fibrillation").
- **Extraction can still be wrong.** Negation, uncertainty and ambiguous wording
  can be mislabelled; grounding cannot fix a wrong status.
- **RAG is capped by retrieval.** If the right code is not in the top 5 (e.g.
  "pneumonia" → J18.9), the model abstains. If NLM is unreachable, coding
  abstains. Procedures are not coded.
- **Hosted LLM.** Free-tier limits cause HTTP 429 when runs overlap, and latency
  varies. Repeatability at temperature 0 depends on the model.
- **Urgency is a word list.** It reflects how the note is written, not clinical
  severity.
- **Not for clinical use** without further safety, privacy, security and
  validation work.

## 9. Future work

- A larger, independently labelled test set.
- Embedding-based ICD-10 retrieval to raise the retrieval ceiling.
- An ICD-10-PCS source so procedures can be coded.
- Synonym and abbreviation support in grounding.
- Caching of ICD-10 lookups and parallel coding of terms.
