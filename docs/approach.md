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
Augment + generate: prompt icd10_select.md gets the term, status, evidence span,
      │   the other conditions coded from the same note, and the numbered candidate
      │   list → LLM returns {"index", "confidence", "reason"}
      ↓
Validate: index in range? code matches the candidate at that index?
      │   confidence ≥ MEDEXTRACT_ICD10_MIN_CONF (0.6)? validate_code(code) ok?
      ↓
Accept (needs_review if confidence < 0.8)  ──or──  Abstain (code: null, needs_review: true)
```

- The LLM returns an **index**, not a code, so it can only pick a retrieved code. A code it adds that differs from the candidate at its index is rejected as hallucinated.
- Combination codes: the prompt lists the note's other codeable conditions (diagnosis and history, not symptoms, denied or family-history items) and tells the model to prefer a candidate whose description names one of them. Without this, a note documenting "type 2 diabetes mellitus with hyperglycemia" that extraction split into two diagnoses was coded E11.9 + R73.9; with it both terms resolve to E11.65, and the second entry's `resolution_path` ends with `shared_code_with:<term>`.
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
- LLM: a hosted OpenAI-compatible chat API (Groq). No local/offline model.
- ICD-10: retrieval from the NLM Clinical Table Search Service + LLM selection + validation (bounded tool calls).

The model is Groq `qwen/qwen3.8-27b`, chosen on extraction quality, structured-output reliability, latency, available resources and API limits — see Section 9.

## 9. Model Selection

**In use:** Groq `qwen/qwen3.8-27b` through the OpenAI-compatible adapter, temperature 0, for extraction, repair and ICD-10 candidate selection. The model is one environment variable (`MEDEXTRACT_MODEL`); no pipeline code depends on it.

**Candidates.** On 2026-12-03 the Groq account's `/models` list offered three general chat models suitable for this task: `openai/gpt-oss-20b`, `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`. (Llama 3.3 70B, considered earlier, is no longer served. The other listed models are speech, guard/safety classifiers, or a 4K-context Arabic model.) All three were run on the same 30-note labelled set with prompt `final` and ICD-10 `rag`:

| metric | gpt-oss-20b | gpt-oss-120b | qwen3.8-27b |
|---|---|---|---|
| report (`eval/reports/`) | `eval_20261202T053104Z` | `eval_20261202T060559Z` | `eval_20261203T123325Z` |
| precision / recall / F1 | 0.817 / 0.716 / 0.763 | 0.813 / 0.753 / 0.782 | 0.816 / 0.765 / **0.790** |
| valid JSON on first try | 1.000 | 1.000 | 1.000 |
| facts dropped as unsupported | 0.070 | 0.067 | **0.000** |
| ICD-10 top-1 / abstain / wrong (harness) | 0.778 / 0.222 / 0 | 0.778 / 0.222 / 0 | 0.778 / 0.222 / 0 |
| urgency accuracy | 0.714 | 0.714 | 0.714 |
| latency p50 (ms) | 17,139 | 13,584 | 16,736 |
| failed notes | 0 | 0 | 0 |

Command: `python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode rag [--model <id>]`.

Notes on the table:
- ICD-10: all three abstained on "pneumonia" (J18.9 is not in NLM's top retrieved candidates). For 120b and Qwen the second "abstention" is a scoring artefact: extraction wrote "acute myocardial infarction" and RAG coded it I21.9 (the gold code), but the harness matches gold terms by exact string.
- Latency is not a fair speed comparison: runs were sequential or overlapping on the free tier and dominated by rate-limit pacing (8K tokens/minute). On a single isolated call, Qwen extracted a short note in about 2 s using 284 output tokens; gpt-oss models also spend hidden reasoning tokens.
- With 30 notes, F1 differences of 0.02–0.03 are close to run-to-run noise (gpt-oss-20b's F1 moved by 0.008 between two same-day runs).

**Reading and choice.** JSON validity, ICD-10 and urgency results are tied across the three models. Qwen was chosen because it:
- leads on F1 (0.790, mainly recall) — with the caveat above that 0.02–0.03 is close to noise on 30 notes;
- had **no facts dropped by grounding** (0% vs about 7%), i.e. its evidence spans were always copied verbatim from the note;
- spends no hidden reasoning tokens, which matters on the free tier's 8K tokens/minute limit;
- was **fully consistent** in the consistency eval: 5 runs of each of 10 notes produced identical output (fully identical rate 1.000), where gpt-oss-20b varied in free-text wording and confidence numbers (0.500).

The gpt-oss models remain documented as the compared alternatives; switching back is one line (`MEDEXTRACT_MODEL`). The Qwen labelled eval (`eval_20261203T123325Z`) and consistency run (`consistency_20261203T125649Z`) were recorded with ICD-10 selection prompt v1, before the combination-code change (v2, see §5).

| criterion | gpt-oss-20b | gpt-oss-120b | qwen3.8-27b (in use) |
|---|---|---|---|
| JSON / schema reliability | 1.000 first-pass (measured); JSON mode sometimes rejected on long inputs, handled by plain-mode fallback | 1.000 (measured) | 1.000 (measured) |
| extraction quality | F1 0.763 | F1 0.782 | F1 0.790 |
| evidence copied verbatim | 7% of facts dropped | 6.7% dropped | 0% dropped |
| reasoning tokens | yes (hidden reasoning counts toward limits) | yes | none observed |
| rate limits (Groq) | 30 RPM, 1K RPD, 8K TPM, 200K TPD ¹ — daily cap hit during evaluation | same listed limits ¹ | 1K RPD, 8K TPM (response headers, 2026-12-03); daily token cap not shown; per-minute limit hit when two runs overlapped |
| temperature-0 behaviour (10 notes × 5 runs) | not fully deterministic: list-field Jaccard 0.992, ICD-10 code sets 1.000, fully identical 0.500 (`consistency_20261203T123950Z`) | not measured | fully identical 1.000 on every field (`consistency_20261203T125649Z`) |

¹ console.groq.com/docs/rate-limits, checked 2026-12-02; the page is ambiguous about free vs developer tier.

A small local model (e.g. Qwen2.5-1.5B) was considered and not run: no API limits or cost, but slow without a GPU and likely weaker at following a long schema and status rules.

**Why an instruction-tuned LLM + prompt engineering + RAG, not fine-tuning.**
- No labelled training data: the only labels are 30 author-written notes, far too few to fine-tune on and needed for evaluation.
- The facts must come from the note, and the codes from the code database — not from model weights. Grounding enforces the first; RAG over the live NLM service enforces the second. A fine-tuned model would still have to be checked the same way.
- Updates need no retraining: ICD-10 changes every year and NLM reflects that; a prompt change or a model swap is a config change.

## 10. Risks & Limitations

- Public/synthetic data may not represent real clinical note variability.
- Prompting and evidence grounding reduce hallucination but do not eliminate it.
- Negation, uncertainty, and ambiguous terminology can still cause extraction errors.
- ICD-10 terms may have multiple plausible codes. RAG selection quality is capped by retrieval: if the right code is not in the top-k, the LLM cannot pick it (it abstains or picks a close code). If NLM is unreachable, coding abstains.
- Both extraction and ICD-10 selection depend on a hosted LLM: rate limits and latency spikes. Run-to-run variance at temperature 0 is model-dependent: none was seen with Qwen over 10 notes × 5 runs, while gpt-oss-20b varied in wording (consistency eval).
- Free-tier API limits affect throughput.
- The system is not intended for real clinical deployment without additional safety, privacy, security, and validation requirements.

## 11. Future Improvements

- Semantic/embedding-based ICD-10 retrieval (would raise the retrieval ceiling for RAG selection).
- ML-based urgency classification with sufficient labeled data.
- OCR for scanned notes.
- ICD-10 result caching and parallel processing.
- Evaluation on more diverse datasets.
