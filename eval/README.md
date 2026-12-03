# Evaluation

Five harnesses. The extraction runs (1, 2, 4, 5) require a real LLM configured
via env (see `.env.example`); the grounding-robustness run (3) is fully offline
(no LLM). Reports go to `eval/reports/` with a timestamp, the exact command, the
dataset, model and ICD-10 mode.

## 1. Label-free run (real, unlabelled notes)

```bash
python -m eval.prepare_hf_dataset          # build eval/datasets/medical_dialogs_notes.jsonl
python -m eval.run_eval                     # -> eval/reports/
```

Source: HuggingFace `chenhaodev/medical-dialogs-notes` (real clinical notes, **no
gold labels**). Reports only label-free metrics: unsupported-/incoherent-
extraction rate, schema first-pass validity, repair rate, ICD-10 abstention,
mean tool calls, p50/p95 latency. **No P/R/F1** — there are no labels to score
against, and none are invented.

## 2. Labelled subset (P/R/F1)

```bash
python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode rag --model qwen/qwen3.8-27b
python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode deterministic --model qwen/qwen3.8-27b
python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode rag --model openai/gpt-oss-20b   # comparison
```

`labeled_mini.jsonl` — **30 author-constructed** short notes with gold labels for
symptoms (present/negated), diagnoses, medical history, medications, procedures,
urgency, and selected ICD-10 codes.

> **Provenance / honesty.** These notes were written by the author specifically
> to probe extraction, assertion-status handling and coding. They are **not real
> patient data** and contain no PHI. The labels are the author's, so P/R/F1 here
> measure agreement between the pipeline and those labels on controlled,
> in-vocabulary cases — a floor for behavior, **not** a claim of real-world
> clinical accuracy. Run the same file against a real LLM to score that model.

### Recorded results on `labeled_mini.jsonl` (prompt `final`, temperature 0)

Primary model: Groq `qwen/qwen3.8-27b` (2026-12-03). gpt-oss runs (2026-12-02) are
the model comparison.

| metric | **qwen3.8-27b**, rag (`eval_20261203T123325Z`) | gpt-oss-20b, rag (`eval_20261202T053104Z`) | gpt-oss-20b, deterministic (`eval_20261202T053619Z`) | gpt-oss-120b, rag (`eval_20261202T060559Z`) |
|---|---|---|---|---|
| precision / recall / F1 | 0.816 / 0.765 / 0.790 | 0.817 / 0.716 / 0.763 | 0.819 / 0.728 / 0.771 | 0.813 / 0.753 / 0.782 |
| unsupported / incoherent extraction rate | 0.000 / 0.000 | 0.070 / 0.000 | 0.069 / 0.000 | 0.067 / 0.000 |
| schema first-pass validity / repair rate | 1.000 / 0.000 | 1.000 / 0.000 | 1.000 / 0.000 | 1.000 / 0.000 |
| ICD-10 top-1 / abstention / wrong-code | 0.778 / 0.222 / 0.000 | 0.778 / 0.222 / 0.000 | 0.000 / 0.111 / 0.889 | 0.778 / 0.222 / 0.000 |
| ICD-10 invalid-code rate (emitted codes re-checked on NLM) | 0.000 (21 codes) | 0.000 (22 codes) | 0.000 (24 codes) | 0.000 (20 codes) |
| urgency accuracy | 0.714 | 0.714 | 0.714 | 0.714 |
| latency p50 / p95 (ms) | 16,736 / 31,690 | 17,139 / 29,268 | 9,276 / 17,388 | 13,584 / 24,680 |
| failed notes | 0 | 0 | 0 | 0 |

The Qwen run used ICD-10 selection prompt v1 (before the combination-code change).
Latency is dominated by free-tier rate-limit pacing and is not a speed comparison.

ICD-10 metrics are over the 9 gold-labelled terms. `wrong-code` = a non-null code
that is not the gold code; `invalid-code` = an emitted code that an independent
NLM lookup cannot find (denominator: all emitted codes). The ICD-10 figures
previously recorded here (0.889 top-1) came from a local code set that has been
removed; against live NLM the deterministic agent takes the top lexical hit and is
wrong on 8 of 9 terms (e.g. "hypertension" → K76.6 Portal hypertension).
`eval_20261202T*` reports are written with the exact command; per-note outputs go
to `eval/reports/runs/` (not tracked).

For gpt-oss-120b and Qwen, one of the two ICD-10 "abstentions" is a scoring
artefact: the harness matches gold ICD-10 terms by exact string, and extraction
named "acute myocardial infarction" (coded I21.9, the gold code) where the gold
key is "myocardial infarction". The other is "pneumonia" (J18.9 not retrieved).

> Caveat: `labeled_mini` is a 30-note, author-constructed, in-vocabulary set — a
> floor on behaviour, **not** a real-world clinical-accuracy claim. A hosted model
> varies run to run (see §4).

## 3. Grounding robustness (the anti-hallucination metric)

```bash
python -m eval.grounding_eval
```

`grounding_adversarial.jsonl` — crafted `{note, injected_LLM_output, expected}`
pairs fed **directly into `ground()`** (no model), isolating the grounding
decision. Half are unsupported facts whose evidence exists in the note but does
not support the claim (e.g. diagnosis "pneumonia" cited to "Patient reports
cough."); half are genuinely supported. Metrics:

- `rejection_rate` — fraction of unsupported facts correctly dropped (target 1.0)
- `retention_rate` — fraction of supported facts correctly kept (target 1.0)
- `false_accept` — unsupported facts wrongly kept (the dangerous error; target 0)
- `false_reject` — supported facts wrongly dropped (recall cost; target 0)

This is the direct measure of the fact↔evidence coherence gate in
`pipeline/validate.py`. A regression test (`tests/test_grounding_eval.py`) locks
it at 1.0 / 1.0 on the curated set.

## 4. Consistency (repeated runs)

```bash
python -m eval.consistency_eval                     # 10 notes x 5 runs, ICD-10 rag
python -m eval.consistency_eval --n 10 --k 5 --dataset eval/datasets/labeled_mini.jsonl \
    --icd10-mode rag --sleep 2
```

Runs each of the first N notes through the full pipeline K times with identical
settings (temperature 0) and measures how much the final validated output varies:

- per-field agreement: mean pairwise Jaccard across the K runs for list fields
  (symptoms, diagnosis, medical_history, medications as name|dose|frequency|duration,
  procedures); pairwise exact match for chief_complaint, urgency, follow_up;
- ICD-10 code agreement: share of notes whose set of non-null codes is identical
  in all K runs (plus mean pairwise Jaccard);
- urgency agreement: share of notes with the same urgency in all K runs;
- fully identical rate: share of notes whose whole flat output is identical in all
  K runs (also reported ignoring the ICD-10 confidence numbers).

Writes `eval/reports/consistency_<timestamp>.{json,md}` (per-note outputs are in
the JSON). `--sleep` paces calls; 429s are handled by the client's retry/backoff.
The metric functions are unit-tested in `tests/test_consistency_metrics.py`.

Recorded results (10 notes × 5 runs, ICD-10 rag, 0 failed runs each):

| measure | qwen3.8-27b (`consistency_20261203T125649Z`) | gpt-oss-20b (`consistency_20261203T123950Z`) |
|---|---|---|
| mean list-field Jaccard | 1.000 | 0.992 (procedures 0.960) |
| chief_complaint / follow_up exact match | 1.000 / 1.000 | 0.960 / 0.940 |
| ICD-10 code-set agreement | 1.000 | 1.000 |
| urgency agreement | 1.000 | 1.000 |
| fully identical output | 1.000 | 0.500 (0.700 ignoring ICD-10 confidence) |

Clinical content and codes were stable for both models; gpt-oss-20b varied in
free-text wording and confidence numbers, Qwen did not vary at all.

## 5. Prompt comparison (extraction prompt V1 → V2 → V3 → Final)

```bash
python -m eval.compare_prompts --dataset eval/datasets/labeled_mini.jsonl --n 10 --model qwen/qwen3.8-27b
```

Runs the first N notes once per extraction prompt version
(`MEDEXTRACT_PROMPT_VERSION` = `v1`|`v2`|`v3`|`final`) and writes one table to
`eval/reports/prompt_comparison_<timestamp>.{json,md}`. ICD-10 runs in
`deterministic` mode by default (`--icd10-mode`), so the comparison measures the
extraction prompt only and spends no tokens on ICD-10 selection. `--sleep`
(default 4 s) paces notes for the free tier. What each version changed is in
`src/medextract/prompts/CHANGELOG.md`.

PROMPT_RESULT_PLACEHOLDER
