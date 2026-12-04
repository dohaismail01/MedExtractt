# MedExtract — Evaluation

How each metric is computed, and every recorded result. Commands to run the
scripts and an index of report files: [eval/README.md](../eval/README.md).
All runs use prompt `final` and temperature 0 unless stated.

## Datasets

| Dataset | Rows | Labels | Used for |
|---|---|---|---|
| `eval/datasets/labeled_mini.jsonl` | 30 | Gold symptoms, diagnoses, history, medications; urgency on 7 notes; 9 gold ICD-10 terms | Quality, model comparison, consistency (first 10), prompt comparison (first 10) |
| `eval/datasets/grounding_adversarial.jsonl` | 16 | Each row: a note, an injected model output, and `reject` (8) or `keep` (8) | Relevance: the grounding check alone, no LLM |
| `eval/datasets/medical_dialogs_notes.jsonl` | built by `python -m eval.prepare_hf_dataset` | None | Label-free checks on real notes (HuggingFace `chenhaodev/medical-dialogs-notes`); first 50 notes, run on 2026-12-04 ([Real notes](#real-notes-label-free)); the file itself is not tracked |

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
highest F1, mostly from recall. The Qwen run used ICD-10 selection prompt v1. A
re-run on 2026-12-04 with the current selection prompt (v2), `eval_20261204T134401Z`,
gave the same extraction, ICD-10 and urgency numbers (20 codes checked instead of 21).

### ICD-10: RAG vs string matching (30 notes)

`python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode rag|deterministic --model <id>`

| metric | RAG, qwen3.8-27b (`eval_20261204T134401Z`) | string matching, qwen3.8-27b (`eval_20261204T135156Z`) | RAG, gpt-oss-20b (`eval_20261202T053104Z`) | string matching, gpt-oss-20b (`eval_20261202T053619Z`) |
|---|---|---|---|---|
| ICD-10 correct | **7/9** | 0/9 | **7/9** | 0/9 |
| ICD-10 abstained | 2/9 | 1/9 | 2/9 | 1/9 |
| ICD-10 wrong code | 0/9 | 8/9 | 0/9 | 8/9 |
| invalid codes emitted | 0 of 20 | 0 of 24 | 0 of 22 | 0 of 24 |
| precision / recall / F1 (extraction, unchanged by ICD-10 mode) | 0.816 / 0.765 / 0.790 | 0.816 / 0.765 / 0.790 | 0.817 / 0.716 / 0.763 | 0.819 / 0.728 / 0.771 |

Reading: on both models, string matching takes NLM's top lexical hit and is wrong
on 8 of 9 terms (e.g. "hypertension" → K76.6 portal hypertension, "type 2
diabetes" → E23.2 diabetes insipidus). RAG picks the right code or abstains. The
Qwen pair was run on 2026-12-04 with the current prompts (ICD-10 selection v2).
In the Qwen string-matching run, one note's first output failed schema validation
and one repair call fixed it (valid JSON on first try 0.967, repair rate 0.033);
the RAG run the same day needed no repair. Extraction F1 was the same in both.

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
byte-identical. The Qwen run used ICD-10 selection prompt v1. Outside this test,
one of 30 notes needed a schema repair in one 2026-12-04 run and not in another
(see the RAG vs string matching table), so repeatability is high but not guaranteed.

---

## Real notes (label-free)

`python -m eval.prepare_hf_dataset --limit 50 --out eval/datasets/medical_dialogs_notes.jsonl`, then
`python -m eval.run_eval --dataset eval/datasets/medical_dialogs_notes.jsonl --icd10-mode rag --model qwen/qwen3.8-27b --sleep 10`

The first 50 notes of the HuggingFace set: external clinical notes, not written
by the authors, and much longer than `labeled_mini` (about 2,600 characters on average, up to 4,800).
There are no gold labels, so only the label-free metrics apply. Report:
`eval_20261204T151608Z`; ICD-10 breakdown from the per-note file
`eval/reports/runs/eval_20261204T151608Z.jsonl` (not tracked).

| metric | value |
|---|---|
| notes scored / failed | 31 / 19 (all 19 failures: Groq free-tier rate limit, HTTP 429) |
| valid JSON on first try / repair rate | 1.000 / 0.000 |
| facts dropped as unsupported / incoherent | 0.020 / 0.010 |
| ICD-10 terms sent to the coder | 166 |
| — procedures, not coded by design (no ICD-10-PCS source) | 73 |
| — codes emitted by RAG | 33 (1 flagged `needs_review`) |
| — codes emitted by the string-matching fallback after a rate-limited selection call | 13 (all flagged `needs_review`) |
| — abstained: no candidates retrieved / no fitting candidate / selection call failed | 9 / 36 / 2 |
| invalid codes emitted | 0 of 46 |
| latency p50 / p95 (ms) | 58,479 / 143,243 |

Reading: on long real notes the extraction stage held up: every output was valid
JSON on the first try and grounding removed only 2% + 1% of facts. ICD-10 coding is
where real notes are harder. Of the 93 condition terms, RAG coded 33 and abstained
on 47, mostly because NLM's top 5 did not contain a fitting code (e.g. "diabetes"
→ only insipidus, neonatal and history codes; "radiation pneumonitis" → no J70.0).
The model declined these instead of picking a wrong candidate. No emitted code was
invalid. This confirms the retrieval ceiling listed under limitations. Latency and
the 19 failed notes are free-tier effects: long notes plus several ICD-10 calls
per note exceed 8K tokens/minute.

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
