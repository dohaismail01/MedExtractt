# Evaluation scripts

Run from the repo root. Scripts 1, 2 and 4 call the LLM set in `.env`
(`--model` overrides it); script 3 is offline. Metric definitions and results:
[docs/EVALUATION.md](../docs/EVALUATION.md).

| # | Script | Command |
|---|---|---|
| 1 | Labelled eval (quality, relevance) | `python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode rag --model qwen/qwen3.8-27b` |
| 2 | Same, ICD-10 string matching | `python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode deterministic --model <id>` |
| 3 | Grounding on adversarial cases (offline) | `python -m eval.grounding_eval` |
| 4 | Consistency (10 notes × 5 runs) | `python -m eval.consistency_eval --dataset eval/datasets/labeled_mini.jsonl --n 10 --k 5 --icd10-mode rag --model <id>` |
| — | Build the label-free HF set | `python -m eval.prepare_hf_dataset --limit 50 --out eval/datasets/medical_dialogs_notes.jsonl`, then `python -m eval.run_eval --dataset eval/datasets/medical_dialogs_notes.jsonl --icd10-mode rag --model <id>` |
| — | Re-run saved test cases | `python -m eval.regen_test_cases TC01 TC11` (rewrites `examples/test_cases/`) |

`run_eval` takes `--sleep <s>` to pace calls under Groq's
free-tier limit. Per-note outputs go to `eval/reports/runs/` (not tracked).

## Reports (`eval/reports/`)

| File | Run | Cited in |
|---|---|---|
| `eval_20261204T134401Z.{json,md}` | Labelled eval, qwen3.8-27b, ICD-10 rag, 30 notes, current prompts | README, REPORT §2, EVALUATION |
| `eval_20261204T135156Z.{json,md}` | Labelled eval, qwen3.8-27b, ICD-10 deterministic, 30 notes | README, EVALUATION |
| `eval_20261204T151608Z.{json,md}` | Label-free eval, qwen3.8-27b, ICD-10 rag, 50 HuggingFace notes (31 scored) | README, REPORT §6, EVALUATION |
| `eval_20261203T123325Z.{json,md}` | Labelled eval, qwen3.8-27b, ICD-10 rag, 30 notes | README, REPORT §2, EVALUATION |
| `eval_20261202T053104Z.{json,md}` | Labelled eval, gpt-oss-20b, ICD-10 rag, 30 notes | README, REPORT §2, EVALUATION |
| `eval_20261202T053619Z.{json,md}` | Labelled eval, gpt-oss-20b, ICD-10 deterministic, 30 notes | README, EVALUATION |
| `eval_20261202T060559Z.{json,md}` | Labelled eval, gpt-oss-120b, ICD-10 rag, 30 notes | REPORT §2, EVALUATION |
| `consistency_20261203T125649Z.{json,md}` | Consistency, qwen3.8-27b, 10 notes × 5 runs | README, REPORT §2, EVALUATION |
| `consistency_20261203T123950Z.{json,md}` | Consistency, gpt-oss-20b, 10 notes × 5 runs | REPORT §2, EVALUATION |
| `grounding_20261203T164657Z.json` | Adversarial grounding, 16 cases (output of `python -m eval.grounding_eval`) | README, EVALUATION |
