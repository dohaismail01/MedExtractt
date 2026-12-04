# MedExtract — Project Report

Clinical note → validated structured JSON + ICD-10 code suggestions.
Research prototype, not a medical device.

Contents: [1 Idea](#1-idea-and-purpose) · [2 Model selection](#2-model-selection) ·
[3 Architecture](#3-system-architecture) · [4 Implementation](#4-implementation) ·
[5 GenAI techniques](#5-genai-techniques) · [6 Testing and evaluation](#6-testing-and-evaluation) ·
[7 Limitations](#7-limitations) · [8 Future work](#8-future-work)

---

## 1. Idea and purpose

**Problem.** Turning a free-text clinical note into structured data by hand is
slow. A plain LLM call is fast but can invent facts and codes, and its output
shape can drift.

**What MedExtract does.** It reads one note and returns a fixed-shape JSON record:
chief complaint, symptoms, diagnoses, medical history, medications (name, dose,
frequency, duration), procedures, follow-up, a short summary, risk words with an
urgency level, and ICD-10-CM code suggestions. Each fact keeps a status
(`present`, `negated`, `historical`, `family_history`, `uncertain`) and the exact
evidence span from the note.

**Target users.** Clinicians and clinical staff who want a quick structured view
of a note that they can check against the source text.

**Scope — what it does not do.**
- It does not diagnose, recommend treatment or triage. Urgency only reflects
  risk words written in the note ("severe", "acute").
- It does not produce final billing codes. Codes are suggestions for review.
- It does not code procedures (no free ICD-10-PCS service).
- English notes only.

---

## 2. Model selection

**In use:** Groq `qwen/qwen3.8-27b` through an OpenAI-compatible adapter,
temperature 0, for extraction, repair and ICD-10 candidate selection. The model
is one setting (`MEDEXTRACT_MODEL`); no pipeline code depends on it.

**Candidates.** On 2026-12-03 the Groq account offered three general chat models
that fit the task: `openai/gpt-oss-20b`, `openai/gpt-oss-120b` and
`qwen/qwen3.8-27b`. (Llama 3.3 70B is no longer served. The other listed models
are speech models, safety classifiers or a 4K-context Arabic model.) All three ran
on the same 30 labelled notes with prompt `final` and ICD-10 `rag`:

| metric | gpt-oss-20b | gpt-oss-120b | qwen3.8-27b (in use) |
|---|---|---|---|
| precision / recall / F1 | 0.817 / 0.716 / 0.763 | 0.813 / 0.753 / 0.782 | 0.816 / 0.765 / **0.790** |
| valid JSON on first try | 1.000 | 1.000 | 1.000 |
| facts dropped as unsupported | 0.070 | 0.067 | **0.000** |
| ICD-10 top-1 / abstain / wrong | 0.778 / 0.222 / 0 | 0.778 / 0.222 / 0 | 0.778 / 0.222 / 0 |
| urgency accuracy | 0.714 | 0.714 | 0.714 |
| fully identical over 5 runs (10 notes) | 0.500 | not measured | **1.000** |
| hidden reasoning tokens | yes | yes | none seen |
| reports | `eval_20261202T053104Z`, `consistency_20261203T123950Z` | `eval_20261202T060559Z` | `eval_20261203T123325Z`, `eval_20261204T134401Z`, `consistency_20261203T125649Z` |

**Why Qwen.**
- It ties the others on JSON validity, ICD-10 and urgency.
- It has the highest F1 (mostly recall). With 30 notes, a 0.02–0.03 F1 gap is
  close to noise.
- Grounding dropped none of its facts: its evidence was always copied verbatim.
- It spends no hidden reasoning tokens, which matters under the free tier's
  8K tokens/minute limit.
- It gave byte-identical output over 5 repeated runs of 10 notes; gpt-oss-20b
  varied in wording and confidence numbers.

The Qwen runs above used ICD-10 selection prompt v1, before the combination-code
change ([5.2](#52-rag-for-icd-10)). A re-run with the current prompt (v2) on
2026-12-04 gave the same numbers (`eval_20261204T134401Z`). Latency is not compared: free-tier pacing
dominated it. Full numbers and caveats: [EVALUATION.md](EVALUATION.md).

**Why not fine-tuning.**
- There is no training data. The only labels are 30 author-written notes, and
  they are needed for testing.
- Facts must come from the note and codes from the code service, not from model
  weights. A fine-tuned model would still need the same checks.
- ICD-10 changes every year. With retrieval from the live NLM service, a code
  update needs no retraining; a model swap is one setting.

**Why not a small local model.** A model such as Qwen2.5-1.5B was considered and
not run. It has no API limits or cost, but is slow without a GPU and likely weaker
at following a long schema with status rules.

---

## 3. System architecture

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
cannot add clinical facts.

| Component | Location | What it does |
|---|---|---|
| API | `api/` | FastAPI: `POST /extract` (flat JSON), `POST /extract/rich` (statuses, evidence offsets, ICD-10 audit trail), `POST /redact`, `GET /health`. |
| Pipeline runner | `service.py` | Runs the stages in order and builds the response with run metadata (model, prompt version, repair attempts, dropped facts, latency). |
| Extraction | `pipeline/extract.py`, `llm/` | One chat call with the extraction prompt, temperature 0, JSON mode. Falls back to plain mode if the provider rejects JSON mode. Retries HTTP 429/5xx with backoff. |
| Validation and grounding | `pipeline/validate.py`, `schemas.py` | Checks the JSON against Pydantic models, then checks every fact against the note ([5.3](#53-output-control)). |
| Repair | `pipeline/repair.py` | On a schema error, sends the errors and the model's own output back for correction. At most 2 attempts. |
| ICD-10 RAG | `icd10/` | Retrieves candidates from NLM, lets the LLM pick one or none, re-validates ([5.2](#52-rag-for-icd-10)). |
| Summary and risk | `pipeline/summary.py`, `pipeline/risk.py` | Deterministic. The summary is a template worded by status. Risk matches a word list (`data/risk_lexicon.json`) against validated evidence. |
| Safety | `safety.py`, `api/` | Rejects empty or oversized input (50 KB, on `/extract` and `/redact`), optional identifier masking, optional API key; by default only the local UI may call the API from a browser. Note text is never logged. |
| Frontend | `frontend/` | React + TypeScript UI: paste a note, see facts by status with highlighted evidence, medications, urgency and ICD-10 codes with their audit trail. |

Paths are relative to `src/medextract/`.

---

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
| Grounding before any later stage | Summary, risk and coding only ever see facts backed by the note. |
| ICD-10 selection by index, not by code | The model can only pick a retrieved code; it cannot write a new one. |
| Abstention is a valid result | `code: null, needs_review: true` is better than a wrong code. |
| Bounded calls | At most 2 repairs per note; at most 5 ICD-10 tool calls per term and 25 per note; one selection call per term. |
| Deterministic summary and risk | No extra LLM call that could add facts. |
| Every setting is an environment variable | Model, thresholds and ICD-10 mode change without code changes ([`.env.example`](../.env.example)). |

**Swapping the model.** Set `MEDEXTRACT_MODEL` (and, for another provider,
`MEDEXTRACT_LLM_BASE_URL` and the key). Evaluation scripts also take `--model`.

---

## 5. GenAI techniques

### 5.1 Prompt engineering

Prompts live in [`src/medextract/prompts/`](../src/medextract/prompts/), with
design notes in [CHANGELOG.md](../src/medextract/prompts/CHANGELOG.md). One
extraction prompt is used: `extraction_final.md`.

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

Other techniques in the prompts:
- **Role prompting:** the output is "checked by physicians and an automated validator".
- **Output schema in the prompt** plus a **one-shot example**, JSON-only system message, JSON mode.
- **Closed-choice selection** for ICD-10: numbered candidates, answer with an index or `null`.
- **Error-driven repair:** the repair prompt feeds back the validator's messages and
  the model's own output, and forbids new facts.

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
  exist or are close but wrong. Here every code comes from the official service
  and is re-checked. Plain string matching has the opposite problem: it cannot
  judge between close codes. For "hypertension", NLM's top lexical hits are
  portal, neonatal and resistant hypertension; string matching picks one of those,
  while the LLM picks I10.
- **Combination codes.** The prompt lists the note's other coded conditions and
  asks the model to prefer a candidate that names one of them. So "type 2 diabetes
  mellitus" + "hyperglycemia" both resolve to E11.65 instead of E11.9 + R73.9; the
  second entry's audit trail ends with `shared_code_with:<term>`.
- **Audit trail.** Candidates, choice, confidence, reason and validation are saved
  in `resolution_path` and shown in the UI.
- **Fallback.** `MEDEXTRACT_ICD10_MODE=deterministic` uses string matching only
  (no LLM). RAG mode also falls back to it if the selection call fails.

### 5.3 Output control

| Control | How it works |
|---|---|
| Schema validation | The model's JSON is parsed into Pydantic models. Missing scalars become `null`, missing lists `[]`; the shape never changes. |
| Bounded repair | On a schema error the model gets the error messages and its own output, up to 2 times. Then the request fails with a clear error instead of returning a half-valid object. |
| Evidence grounding — location | Each fact's evidence span must be found in the note (exact match, then RapidFuzz ≥ 90). |
| Evidence grounding — coherence | At least 50% of the fact's content words must appear in that evidence. This drops a fact like "pneumonia" cited to "Patient reports cough." |
| Counting | Dropped facts are counted (`unsupported_dropped`, `incoherent_dropped`), so grounding failures are measured. |

---

## 6. Testing and evaluation

| Brief word | Headline result | Detail |
|---|---|---|
| Quality | F1 0.790 on 30 labelled notes; 100% valid JSON on first try; ICD-10 RAG 7/9 correct vs 0/9 for string matching (on both Qwen and gpt-oss-20b) | [EVALUATION.md › Quality](EVALUATION.md#quality) |
| Relevance | 0% of Qwen's facts dropped as unsupported; 8/8 unsupported facts rejected and 8/8 supported kept on the adversarial set | [EVALUATION.md › Relevance](EVALUATION.md#relevance) |
| Consistency | Qwen: identical output in 5 runs of each of 10 notes | [EVALUATION.md › Consistency](EVALUATION.md#consistency) |
| Real case reports (AGBonnet, 30 notes) | TODO: run `python -m eval.run_eval --dataset eval/datasets/augmented_clinical_notes.jsonl --icd10-mode rag --model qwen/qwen3.8-27b` | [EVALUATION.md › Real case reports](EVALUATION.md#real-case-reports-agbonnet-30-notes-icd-10-rag) |

Twelve test cases (TC01–TC12) with input, expected and actual output are in
[TEST_CASES.md](TEST_CASES.md). The `tests/` suite (160 tests) runs offline with
a scripted LLM and a fake code source.

---

## 7. Limitations

- **Small, author-labelled test set.** 30 short notes written for this project.
  Results are a floor, not a real-world accuracy claim. The 30 real case reports
  (AGBonnet) have no hand labels; their medication reference is written by GPT-4.
- **Grounding is word-based.** It cannot check medical truth, and it drops true
  synonyms and abbreviations ("afib" for "atrial fibrillation").
- **Extraction can still be wrong.** Negation, uncertainty and ambiguous wording
  can be mislabelled; grounding removes unsupported facts but cannot fix a wrong
  status.
- **RAG is capped by retrieval.** If the right code is not in the top 5 (e.g.
  "pneumonia" → J18.9), the model cannot pick it and abstains. If NLM is
  unreachable, coding abstains. Procedures are not coded.
- **Hosted LLM.** Free-tier limits (8K tokens/minute) cause HTTP 429 when runs
  overlap, and latency varies. Repeatability at temperature 0 depends on the
  model: Qwen gave identical output in the consistency test, but in one later
  run one of 30 notes needed a schema repair; gpt-oss-20b varied in wording.
- **Evaluation scoring.** Gold ICD-10 terms are matched by exact string, so
  "acute myocardial infarction" coded I21.9 counts as an abstention for gold
  "myocardial infarction".
- **Urgency is a word list.** It reflects how the note is written, not clinical
  severity.
- **Not for clinical use** without further safety, privacy, security and
  validation work.

---

## 8. Future work

- A larger, independently labelled test set.
- Embedding-based ICD-10 retrieval to raise the retrieval ceiling.
- An ICD-10-PCS source so procedures can be coded.
- Synonym and abbreviation support in grounding.
- Caching of ICD-10 lookups and parallel coding of terms.
