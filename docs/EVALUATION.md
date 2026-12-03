# MedExtract — Evaluation

How each metric is computed, and every recorded result. Commands to run the
scripts and an index of report files: [eval/README.md](../eval/README.md).
All runs use prompt `final` and temperature 0 unless stated.

## Datasets

| Dataset | Rows | Labels | Used for |
|---|---|---|---|
| `eval/datasets/labeled_mini.jsonl` | 30 | Gold symptoms, diagnoses, history, medications; urgency on 7 notes; 9 gold ICD-10 terms | Quality, model comparison, consistency (first 10), prompt comparison (first 10) |
| `eval/datasets/grounding_adversarial.jsonl` | 16 | Each row: a note, an injected model output, and `reject` (8) or `keep` (8) | Relevance: the grounding check alone, no LLM |
| `eval/datasets/medical_dialogs_notes.jsonl` | built by `python -m eval.prepare_hf_dataset` | None | Label-free checks on real notes (HuggingFace `chenhaodev/medical-dialogs-notes`); not tracked, no run recorded |

`labeled_mini` notes were written and labelled by the author for this project.
They contain no patient data. They test extraction, status handling and coding on
controlled cases; they are not a sample of real clinical notes.

## Metrics

| Metric | What it measures | Brief word |
|---|---|---|
| Precision / recall / F1 | Extracted present symptoms, diagnoses and medications vs the gold terms; a match means one term contains the other | Quality |
| Valid JSON on first try | Share of notes whose first model output passed schema validation | Quality |
| Repair rate | Share of notes that needed a repair call | Quality |
| ICD-10 top-1 / abstention / wrong-code | For the 9 gold terms: right code / no code / a different code | Quality |
| ICD-10 invalid-code rate | Emitted codes that an independent NLM lookup cannot find | Quality |
| Urgency accuracy | Predicted urgency vs gold, on the 7 notes that have a gold urgency | Quality |
| Facts dropped as unsupported / incoherent | Share of extracted facts removed by grounding (evidence not found / evidence does not support the fact) | Relevance |
| Rejection / retention rate | On the adversarial set: unsupported facts dropped / supported facts kept | Relevance |
| Per-field agreement | Same note run K times: mean pairwise Jaccard for lists, exact match for text fields | Consistency |
| ICD-10 code-set agreement | Share of notes with the same codes in all K runs | Consistency |
| Fully identical rate | Share of notes whose whole flat output is identical in all K runs | Consistency |

---

## Quality

### Model comparison (30 notes, ICD-10 `rag`)

`python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode rag --model <id>`

| metric | **qwen3.8-27b** (`eval_20261203T123325Z`) | gpt-oss-20b (`eval_20261202T053104Z`) | gpt-oss-120b (`eval_20261202T060559Z`) |
|---|---|---|---|
| precision / recall / F1 | 0.816 / 0.765 / **0.790** | 0.817 / 0.716 / 0.763 | 0.813 / 0.753 / 0.782 |
| valid JSON on first try / repair rate | 1.000 / 0.000 | 1.000 / 0.000 | 1.000 / 0.000 |
| ICD-10 top-1 / abstention / wrong-code | 0.778 / 0.222 / 0.000 | 0.778 / 0.222 / 0.000 | 0.778 / 0.222 / 0.000 |
| ICD-10 invalid-code rate | 0.000 (21 codes) | 0.000 (22 codes) | 0.000 (20 codes) |
| urgency accuracy | 0.714 | 0.714 | 0.714 |
| latency p50 / p95 (ms) | 16,736 / 31,690 | 17,139 / 29,268 | 13,584 / 24,680 |
| failed notes | 0 | 0 | 0 |

Reading: the three models tie on JSON validity, ICD-10 and urgency. Qwen has the
highest F1, mostly from recall. The Qwen run used ICD-10 selection prompt v1.

### ICD-10: RAG vs string matching (gpt-oss-20b, 30 notes)

`python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode rag|deterministic --model openai/gpt-oss-20b`

| metric | RAG (`eval_20261202T053104Z`) | string matching (`eval_20261202T053619Z`) |
|---|---|---|
| ICD-10 correct | **7/9** | 0/9 |
| ICD-10 abstained | 2/9 | 1/9 |
| ICD-10 wrong code | 0/9 | 8/9 |
| invalid codes emitted | 0 of 22 | 0 of 24 |
| precision / recall / F1 (extraction, unchanged by ICD-10 mode) | 0.817 / 0.716 / 0.763 | 0.819 / 0.728 / 0.771 |

Reading: string matching takes NLM's top lexical hit and is wrong on 8 of 9 terms
(e.g. "hypertension" → K76.6 portal hypertension, "type 2 diabetes" → E23.2
diabetes insipidus). RAG picks the right code or abstains. This pair is on
gpt-oss-20b; a Qwen string-matching run is not recorded.

### Prompt comparison (V1 → Final)

Not yet measured: the Groq free-tier daily token limit was reached during evaluation. The harness is ready; run:
`python -m eval.compare_prompts --dataset eval/datasets/labeled_mini.jsonl --n 10 --model qwen/qwen3.8-27b --icd10-mode deterministic --sleep 8`
The table in [REPORT §5.1](REPORT.md#51-prompt-engineering) records what each version changed and which failure it fixed, observed while developing the prompts.

---

## Relevance

| metric | value | source |
|---|---|---|
| facts dropped as unsupported, qwen3.8-27b | 0.000 | `eval_20261203T123325Z` |
| facts dropped as unsupported, gpt-oss-20b / gpt-oss-120b | 0.070 / 0.067 | `eval_20261202T053104Z` / `eval_20261202T060559Z` |
| facts dropped as incoherent (all three models) | 0.000 | same reports |
| adversarial set: unsupported facts rejected | 8/8 (rejection rate 1.0) | `grounding_20261203T164657Z.json` |
| adversarial set: supported facts kept | 8/8 (retention rate 1.0) | `grounding_20261203T164657Z.json` |

Command for the adversarial set (offline, no LLM): `python -m eval.grounding_eval`.

Reading: nothing reaches the output without evidence found in the note. Qwen
copied its evidence so that every span was found in the note; the gpt-oss models
had about 7% of facts dropped.

---

## Consistency

`python -m eval.consistency_eval --dataset eval/datasets/labeled_mini.jsonl --n 10 --k 5 --icd10-mode rag --model <id>`

First 10 notes, 5 runs each, identical settings. 0 failed runs in both reports.

| measure | qwen3.8-27b (`consistency_20261203T125649Z`) | gpt-oss-20b (`consistency_20261203T123950Z`) |
|---|---|---|
| symptoms / diagnosis / history / medications (Jaccard) | 1.000 | 1.000 |
| procedures (Jaccard) | 1.000 | 0.960 |
| chief_complaint (exact match) | 1.000 | 0.960 |
| follow_up (exact match) | 1.000 | 0.940 |
| mean list-field Jaccard | 1.000 | 0.992 |
| ICD-10 code-set agreement | 1.000 | 1.000 |
| urgency agreement | 1.000 | 1.000 |
| fully identical output | **1.000** | 0.500 (0.700 ignoring ICD-10 confidence) |

Reading: clinical content and codes were stable for both models. gpt-oss-20b
varied in the wording of free-text fields and in confidence numbers; Qwen was
byte-identical. The Qwen run used ICD-10 selection prompt v1.

---

## Caveats

- **Small, author-labelled set.** 30 notes; F1 differences of 0.02–0.03 are close
  to noise (gpt-oss-20b's extraction F1 moved by 0.008 between two same-day runs).
- **Exact-string ICD-10 scoring.** Gold ICD-10 terms are matched by exact string.
  For gpt-oss-120b and Qwen, one of the two "abstentions" is "acute myocardial
  infarction" coded I21.9 (the gold code) against gold term "myocardial
  infarction". The other is "pneumonia": J18.9 is not in NLM's top candidates.
- **Latency.** Runs went through Groq's free tier (8K tokens/minute) and were
  dominated by rate-limit waits. The numbers are not a speed comparison.
