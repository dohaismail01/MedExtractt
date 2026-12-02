# Clinical Note Structured Extractor with ICD-10 RAG Coding

## 1. Objective

MedExtract turns an unstructured clinical note into structured, validated information: chief complaint, symptoms, diagnoses, history, medications, procedures, follow-up, documentation-based risk/urgency indicators, ICD-10 code suggestions, and a short grounded summary.

Risk/urgency indicators reflect language already present in the note (e.g., "severe," "acute," "radiating pain") — they are not a medical triage judgment and should not be read as one.

**Problem:** structuring clinical notes manually is slow and inconsistent. An unconstrained LLM can help, but may invent facts or return unreliable output.

**Core constraint:**
- Extract only what is explicitly present in the note.
- No diagnosis, treatment recommendations, or invented information.
- ICD-10 codes are suggestions for clinician review, not final coding.

**Target users:** physicians and clinical staff who need a fast, checkable structured view of a note.

## 2. Input & Output

**Input:** a free-text clinical note.

**Output:** a consistent structured JSON object. Extracted clinical facts include a `status` and `evidence` span so they can be checked against the original note.

```json
{
  "chief_complaint": {
    "text": null,
    "evidence": null
  },
  "symptoms": [
    {
      "text": "chest pain",
      "status": "present",
      "evidence": "complaining of severe chest pain"
    }
  ],
  "diagnosis": [],
  "medical_history": [],
  "medications": [
    {
      "name": "amlodipine",
      "dose": "5 mg",
      "frequency": "daily",
      "duration": null,
      "evidence": "amlodipine 5 mg daily"
    }
  ],
  "procedures": [],
  "follow_up": null,
  "summary": null,
  "risk_indicators": [],
  "urgency": null,
  "icd10_codes": []
}
```

Status values: `present`, `negated`, `historical`, `family_history`, `uncertain`.

Missing single values → `null`. Missing lists → `[]`.

ICD-10 codes are added only after extraction has been validated. Each `icd10_codes` entry carries the candidate code, a confidence value, and a `needs_review` flag (see Section 5).

## 3. Approach

```
Clinical Note
      ↓
LLM Extraction
      ↓
Validation
      ↓
Retry / Repair if invalid
      ↓
Validated Data
      ↓
ICD-10 RAG: retrieve top-k (NLM) → LLM select → validate
      ↓
Grounded Summary + Risk Flags
      ↓
Final Output
```

- **LLM Extraction:** extracts information according to the schema and evidence rules.
- **Validation:** checks structure, types, and required fields using Pydantic.
- **Retry / Repair:** re-prompts when validation fails, with a fixed attempt limit.
- **Validated Data:** becomes the source of truth for all downstream stages.
- **ICD-10 RAG (retrieve → LLM select → validate):** retrieves candidate codes for each validated diagnosis from the live NLM ICD-10-CM service, lets the LLM choose one of them (or none), and re-validates the choice before it is returned.
- **Summary + Risk Flags:** generated only from validated structured data. Risk/urgency flags are documentation-based only, not a clinical triage decision.
- **Final Output:** returns the completed structured response.

Keeping downstream stages separate prevents the coding or summary stages from introducing new clinical facts and allows each stage to be evaluated independently.

## 4. Key Design Decisions

- **LLM:** clinical language varies significantly, while a large labeled dataset for a custom extractor is not available. A strong instruction-tuned LLM provides a practical extraction approach.
- **Validation:** ensures malformed or inconsistent output is caught before downstream processing.
- **Evidence grounding (two steps):** each fact's evidence must (1) be locatable in the note and (2) actually *support* the fact — the fact's content words must be covered by the evidence, so an in-note but unrelated span (e.g. citing "Patient reports cough." for a diagnosis of "pneumonia") is rejected. Grounding conservatively drops facts it cannot support, and both drop reasons are counted so remaining hallucination is measured, not assumed.
- **Separate ICD-10 RAG stage:** clinical terms may be abbreviated or worded differently from formal code descriptions, and one term often has several plausible codes. Retrieval supplies real codes; the LLM chooses among them. Keeping this separate from extraction means coding can never add clinical facts.

## 5. ICD-10 RAG (retrieve → LLM select → validate)

The ICD-10 stage works only on diagnoses (and medical-history conditions) that have already been extracted and validated, with status present, historical or uncertain. It never sees symptoms, negated findings or family history, and it cannot create, modify or infer clinical facts.

```
Validated diagnosis term + its evidence span
      ↓
Retrieve: top-k ICD-10-CM candidates from the live NLM service (k = MEDEXTRACT_ICD10_TOP_K, default 5)
      │   exact term first; if it returns fewer than k, merge a broader query
      │   (modifiers dropped, "with …" clause dropped); head noun as last resort
      ↓
Augment + generate: prompt icd10_select.md gets the term, status, evidence span
      │   and the numbered candidate list → LLM returns {"index", "confidence", "reason"}
      ↓
Validate: index in range? code matches the candidate at that index?
      │   confidence ≥ MEDEXTRACT_ICD10_MIN_CONF (0.6)? validate_code(code) ok?
      ↓
Accept (needs_review if confidence < 0.8)  ──or──  Abstain (code: null, needs_review: true)
```

- The LLM returns an **index**, not a code, so it can only pick a retrieved code. A code it adds that differs from the candidate at its index is rejected as hallucinated.
- An out-of-range index, a null pick, unparseable output or low confidence all lead to abstention.
- Candidates, the LLM's choice, its confidence and its reason are written to `resolution_path`, so `/extract/rich` and the UI show the full audit trail.
- Tool calls stay bounded (5 per term, 25 per note). The LLM call is one per coded term.
- `MEDEXTRACT_ICD10_MODE=deterministic` keeps the original string-match agent (direct search → broaden → validate, no LLM). RAG mode also falls back to it if the LLM call fails.
- Procedures (ICD-10-PCS) are not coded: there is no free online PCS service, so procedures abstain with `pcs_unsupported`.

**Why RAG for ICD-10.** An LLM asked for a code from memory can produce codes that do not exist, are retired, or are close but wrong. Retrieving candidates from an authoritative, live code source (NLM ICD-10-CM) and only letting the model choose among them removes that failure: every emitted code was returned by the code service and re-validated. Pure string matching has the opposite weakness: it ranks candidates by surface similarity and misses judgment calls between close codes (specificity, laterality, acuity, "with/without complication"). For example, NLM's top lexical hits for "hypertension" are portal, neonatal and resistant hypertension; the deterministic agent picks one of those, while the LLM, given the same list plus the evidence "History of hypertension", picks I10 (essential hypertension). The combination keeps the code source authoritative and uses the model only for the judgment step.

## 6. Evaluation

Measured results (quality, relevance, consistency) are in the README's
[Evaluation](../README.md#evaluation) section, with the command, date and model
behind each number. The metrics below are what the harnesses compute.

**Extraction**
- Precision / Recall / F1
- Unsupported extraction rate
- Schema validity rate
- First-pass validity and repair rate

**ICD-10**
- Top-1 accuracy
- Abstention / review rate
- Wrong-code rate (non-null code that is not the gold code)
- Invalid-code rate (emitted codes re-checked against NLM)
- RAG vs deterministic, side by side

**Consistency**
- K repeated runs per note: per-field agreement, ICD-10 code-set agreement, urgency agreement, fully identical outputs (`eval/consistency_eval.py`)

**System**
- Average latency per note
- Average ICD-10 tool calls

**Prompt design**

The extraction prompt was developed iteratively (draft → check outputs → fix the failure → repeat); only the final version is kept in the repository. The lessons that shaped it are recorded in `src/medextract/prompts/CHANGELOG.md`.

An optional ablation will compare:

```
LLM only
   ↓
+ Validation
   ↓
+ Retry / Repair
   ↓
+ ICD-10 RAG
```

The ablation has not been run; it remains a possible extension.

## 7. Implementation Plan

1. Prepare dataset and evaluation subset.
2. Build baseline extraction (schema, first prompt draft) and validation/retry-repair.
3. Evaluate the baseline extraction to establish reference metrics before adding more components.
4. Iterate the prompt to the final version, re-checking against the same set.
5. Implement the ICD-10 stage (deterministic agent, then RAG selection), then evaluate it separately.
6. Add grounded summary and risk flags.
7. Integrate through FastAPI.
8. Run full-system evaluation.
9. Build an optional demo.

## 8. Technology Stack

- Python
- FastAPI
- Pydantic
- LLM: a hosted OpenAI-compatible chat API (e.g. Groq GPT-OSS). No local/offline model.
- ICD-10: retrieval from the NLM Clinical Table Search Service + LLM selection + validation (bounded tool calls).

The model is Groq `openai/gpt-oss-20b`, chosen on extraction quality, structured-output reliability, latency, available resources and API limits — see Section 9.

## 9. Model Selection

**Chosen:** Groq `openai/gpt-oss-20b` through the OpenAI-compatible adapter, temperature 0, used for extraction, repair and ICD-10 candidate selection. Switching model is one environment variable (`MEDEXTRACT_MODEL`); no pipeline code changes.

**Measured comparison** (same 30-note labelled set, prompt `final`, ICD-10 `rag`, 2026-12-02; reports in `eval/reports/`):

| metric | `openai/gpt-oss-20b` | `openai/gpt-oss-120b` |
|---|---|---|
| command | `python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode rag` | same + `--model openai/gpt-oss-120b` |
| report | `eval_20261202T053104Z` | `eval_20261202T060559Z` |
| precision / recall / F1 | 0.817 / 0.716 / 0.763 | 0.813 / 0.753 / 0.782 |
| schema first-pass validity | 1.000 | 1.000 |
| repair rate | 0.000 | 0.000 |
| unsupported-extraction rate | 0.070 | 0.067 |
| ICD-10 top-1 / abstention / wrong-code | 0.778 / 0.222 / 0.000 | 0.778 / 0.222 / 0.000 ¹ |
| urgency accuracy | 0.714 | 0.714 |
| latency p50 / p95 (ms) | 17,139 / 29,268 | 13,584 / 24,680 |
| failed notes | 0 | 0 |

¹ One of the two 120b "abstentions" is a scoring artefact: extraction named the term "acute myocardial infarction" and RAG coded it I21.9 (the gold code), but `run_eval` matches gold ICD-10 terms by exact string ("myocardial infarction"). The other is "pneumonia", where J18.9 was not among the retrieved candidates.

Reading: on this set the two models are close. 120b has slightly higher recall (F1 +0.019), but the 20b model's own F1 moved by 0.008 between two runs on the same day, so a 30-note set cannot separate them with confidence. Both produced valid JSON on the first pass for every note, with identical ICD-10 and urgency results. Latency here is dominated by rate-limit pacing (the runs were sequential and share the free-tier per-minute cap), so it is not a fair speed comparison.

`llama-3.3-70b-versatile` (Groq) and a small local model (e.g. Qwen2.5-1.5B) were considered but **not run**; the points below are qualitative.

| criterion | gpt-oss-20b (chosen) | gpt-oss-120b | Llama 3.3 70B (Groq) | Qwen2.5-1.5B (local) |
|---|---|---|---|---|
| JSON / schema reliability | 1.000 first-pass validity measured; JSON mode sometimes rejected on long inputs, handled by a plain-mode fallback + repair | 1.000 measured | not measured; supports JSON mode | not measured; small models drift from complex schemas more often |
| extraction quality | F1 0.763 (measured) | F1 0.782 (measured) | not measured | not measured; expected weaker on negation/status rules |
| latency | hosted, fast inference; reasoning tokens add time | larger model, more compute per token | hosted | CPU/GPU on the user's machine; no network, but slow without a GPU |
| cost / free tier | free tier sufficient for development; lowest price of the three hosted options | higher per-token price | higher per-token price | no API cost; needs local hardware |
| rate limits | Groq lists 30 RPM, 1K RPD, 8K TPM, 200K TPD ² — the daily cap was hit during this evaluation | same listed limits ² | separate limits, not checked | none |
| temperature-0 extraction | works; not fully deterministic (consistency eval: 3/9 notes byte-identical over 5 runs, clinical fields stable) | not measured | not measured | deterministic decoding possible locally |

² From console.groq.com/docs/rate-limits, checked 2026-12-02; the page lists the same values for both gpt-oss models and is ambiguous about whether they are free- or developer-tier limits.

**Why gpt-oss-20b.** It met the reliability bar (every note valid on the first pass, no invalid codes) at the lowest hosted cost, and the measured gap to 120b is within run-to-run variance on this set. Both models have the same listed rate limits, so 120b gives no throughput advantage. 120b is a reasonable drop-in if a larger evaluation shows its recall gain holds.

**Why an instruction-tuned LLM + prompt engineering + RAG, not fine-tuning.**
- No labelled training data: the only labels are 30 author-written notes, far too few to fine-tune on and needed for evaluation.
- The facts must come from the note, and the codes from the code database — not from model weights. Grounding enforces the first; RAG over the live NLM service enforces the second. A fine-tuned model would still have to be checked the same way.
- Updates need no retraining: ICD-10 changes every year and NLM reflects that; a prompt change or a model swap is a config change.


## 10. Risks & Limitations

- Public/synthetic data may not represent real clinical note variability.
- Prompting and evidence grounding reduce hallucination but do not eliminate it.
- Negation, uncertainty, and ambiguous terminology can still cause extraction errors.
- ICD-10 terms may have multiple plausible codes. RAG selection quality is capped by retrieval: if the right code is not in the top-k, the LLM cannot pick it (it abstains or picks a close code). If NLM is unreachable, coding abstains.
- Both extraction and ICD-10 selection depend on a hosted LLM: rate limits, latency spikes, and some run-to-run variance even at temperature 0 (measured in the consistency eval).
- Free-tier API limits affect throughput.
- The system is not intended for real clinical deployment without additional safety, privacy, security, and validation requirements.

## 11. Future Improvements

- Semantic/embedding-based ICD-10 retrieval (would raise the retrieval ceiling for RAG selection).
- ML-based urgency classification with sufficient labeled data.
- OCR for scanned notes.
- ICD-10 result caching and parallel processing.
- Evaluation on more diverse datasets.
