# Evaluation reports

Every number in the [main README](../../README.md) comes from one of these files. Each report's
header repeats its command, dataset and the provider and model that answered. All LLM runs: prompt
`final` (the prompt is now `final-v3`, see the main README), temperature 0, 0 failed notes or runs. Commands are run from the repository root as
`python -m eval.evaluate …`.

| report | what it measures | command (`python -m eval.evaluate …`) | dataset | model · provider | notes | cited in README |
|---|---|---|---|---|---|---|
| [`eval_20261205T130733Z.md`](eval_20261205T130733Z.md) | extraction P / R / F1 per field, valid JSON on first try, repair rate, facts dropped by grounding | `quality --dataset eval/datasets/maccrobat_30.jsonl --icd10-mode deterministic --model nvidia/nemotron-3.5-super-vl:free --sleep 4` | `maccrobat_30.jsonl` (30 notes) | `nvidia/nemotron-3.5-super-vl:free` · openrouter.ai | main quality run (Nemotron, the model in use) | [Results at a glance](../../README.md#results-at-a-glance), [Model selection](../../README.md#5-model-selection), [Quality](../../README.md#quality), [Relevance](../../README.md#relevance), [Test cases](../../README.md#7-test-cases) (TC07 note) |
| [`eval_20261205T135943Z.md`](eval_20261205T135943Z.md) | same measures as above | `quality --dataset eval/datasets/maccrobat_30.jsonl --icd10-mode deterministic --model openai/gpt-oss-120b --base-url https://api.groq.com/openai/v1 --api-key-env MEDEXTRACT_GROQ_API_KEY --no-fallback --sleep 30` | `maccrobat_30.jsonl` (30 notes) | `openai/gpt-oss-120b` · api.groq.com | comparison model | [Results at a glance](../../README.md#results-at-a-glance), [Model selection](../../README.md#5-model-selection), [Quality](../../README.md#quality) |
| [`icd10_20261205T140101Z.md`](icd10_20261205T140101Z.md) | ICD-10 coding of the gold terms: correct / abstained / wrong / invalid codes | `icd10 --mode rag --no-fallback --sleep 2` | `icd10_gold.jsonl` (15 terms) | `nvidia/nemotron-3.5-super-vl-120b-a12b` · integrate.api.nvidia.com | RAG, main ICD-10 result | [Results at a glance](../../README.md#results-at-a-glance), [Quality](../../README.md#quality) |
| [`icd10_20261205T142026Z.md`](icd10_20261205T142026Z.md) | same measures as above | `icd10 --mode deterministic` | `icd10_gold.jsonl` (15 terms) | no LLM (string matching on the NLM service) | string-matching baseline | [Results at a glance](../../README.md#results-at-a-glance), [Quality](../../README.md#quality) |
| [`icd10_20261205T145332Z.md`](icd10_20261205T145332Z.md) | same measures, plus terms where a rewrite round ran | `icd10 --mode rag --rewrite off --no-fallback --sleep 2` | `icd10_gold.jsonl` (15 terms) | `nvidia/nemotron-3.5-super-vl-120b-a12b` · integrate.api.nvidia.com | RAG, **rewrite off** | [Quality](../../README.md#quality) (query rewriting) |
| [`icd10_20261205T145457Z.md`](icd10_20261205T145457Z.md) | same as above | `icd10 --mode rag --rewrite on --no-fallback --sleep 2` | `icd10_gold.jsonl` (15 terms) | `nvidia/nemotron-3.5-super-vl-120b-a12b` · integrate.api.nvidia.com | RAG, **rewrite on** | [Quality](../../README.md#quality) (query rewriting) |
| [`summaries_20261206T190040Z.md`](summaries_20261206T190040Z.md) (+ [`.json`](summaries_20261206T190040Z.json)) | generated summaries: sentences kept / dropped by reason, facts cited, readability | `summaries --dataset eval/datasets/maccrobat_30.jsonl --offset 10 --limit 10 --no-fallback --sleep 2` | `maccrobat_30.jsonl`, notes 11–20 (MAC056–MAC139) | `nvidia/nemotron-3.5-super-vl-120b-a12b` · integrate.api.nvidia.com | **current pipeline (notes 11–20)**: summary prompt v3 and the fixes after the first runs (extraction prompt `final-v2`; the later untrusted-input guard is not in this run); these notes are no longer unseen; the `.json` holds the MAC114 example | [Results at a glance](../../README.md#results-at-a-glance), [Generated summaries](../../README.md#generated-summaries-1), [Changes after the reported runs](../../README.md#changes-after-the-reported-runs), [Limitations](../../README.md#10-limitations) |
| [`summaries_20261205T153922Z.md`](summaries_20261205T153922Z.md) (+ [`.json`](summaries_20261205T153922Z.json)) | same as above | `summaries --dataset eval/datasets/maccrobat_30.jsonl --offset 10 --limit 10 --no-fallback --sleep 2` | `maccrobat_30.jsonl`, notes 11–20 (MAC056–MAC139) | `nvidia/nemotron-3.5-super-vl-120b-a12b` · integrate.api.nvidia.com | **notes 11–20 at the time**: prompt v2, checks as they were then; these notes were unseen; source of the offline re-check | [Generated summaries](../../README.md#generated-summaries-1), [Limitations](../../README.md#10-limitations) |
| [`summaries_20261205T145851Z.md`](summaries_20261205T145851Z.md) (+ [`.json`](summaries_20261205T145851Z.json)) | same as above | `summaries --dataset eval/datasets/maccrobat_30.jsonl --limit 10 --no-fallback --sleep 2` | `maccrobat_30.jsonl`, notes 1–10 | `nvidia/nemotron-3.5-super-vl-120b-a12b` · integrate.api.nvidia.com | **development (notes 1–10)**, earlier checks, before the fixes | [Generated summaries](../../README.md#generated-summaries-1) |
| [`grounding_20261205T135836Z.md`](grounding_20261205T135836Z.md) (+ [`.json`](grounding_20261205T135836Z.json)) | grounding step: unsupported facts rejected, supported facts kept | `grounding` | `grounding_maccrobat.jsonl` (40 cases) | no LLM | offline | [Results at a glance](../../README.md#results-at-a-glance), [Relevance](../../README.md#relevance) |
| [`grounding_20261205T174928Z.md`](grounding_20261205T174928Z.md) (+ [`.json`](grounding_20261205T174928Z.json)) | same as above, after the list-cue grounding change | `grounding` | `grounding_maccrobat.jsonl` (40 cases) | no LLM | offline, re-run after the change | [Changes after the reported runs](../../README.md#changes-after-the-reported-runs) |
| [`grounding_20261206T192917Z.md`](grounding_20261206T192917Z.md) (+ [`.json`](grounding_20261206T192917Z.json)) | same as above, after the list-cue rule also accepts an ellipsis ("denies ... dizziness") | `grounding` | `grounding_maccrobat.jsonl` (40 cases) | no LLM | offline, re-run after the change | [Changes after the reported runs](../../README.md#changes-after-the-reported-runs) |
| [`recheck_20261205T175005Z.md`](recheck_20261205T175005Z.md) (+ [`.json`](recheck_20261205T175005Z.json)) | current summary checks applied to the sentences `summaries_20261205T153922Z` dropped | `recheck-summaries --report eval/reports/summaries_20261205T153922Z.json` | that report's stored sentences | no LLM | offline; lower bound (evidence spans not stored) | [Changes after the reported runs](../../README.md#changes-after-the-reported-runs) |
| [`consistency_20261205T141445Z.md`](consistency_20261205T141445Z.md) | agreement over repeated runs: pairwise Jaccard per field, exact match, ICD-10 and urgency agreement, fully identical output | `consistency --dataset eval/datasets/maccrobat_30.jsonl --n 10 --k 5 --icd10-mode deterministic --no-fallback --sleep 2` | `maccrobat_30.jsonl`, first 10 notes × 5 runs | `nvidia/nemotron-3.5-super-vl-120b-a12b` · integrate.api.nvidia.com | ICD-10 `deterministic` | [Results at a glance](../../README.md#results-at-a-glance), [Consistency](../../README.md#consistency) |
| [`errors_20261205T135931Z.md`](errors_20261205T135931Z.md) | missed and extra terms of the main quality run, sorted into error categories by rules | `errors --run eval/reports/runs/eval_20261205T130733Z.jsonl` | `maccrobat_30.jsonl` + per-note records of `eval_20261205T130733Z` | none (offline; the run it analyses was answered by `nvidia/nemotron-3.5-super-vl:free` · openrouter.ai) | offline | [Error analysis](../../README.md#error-analysis) |

The test-case outputs (TC01–TC11) are not a report here: they are in
[`examples/test_cases.json`](../../examples/test_cases.json), each with its `meta.answered_by`.

## Datasets

The first line of each file in [`eval/datasets/`](../datasets/) is a `{"_meta": …}` header (purpose,
source, licence, construction); loaders skip it.

| file | purpose | used by |
|---|---|---|
| [`maccrobat_30.jsonl`](../datasets/maccrobat_30.jsonl) | 30 MACCROBAT2020 case reports with cleaned expert labels | `eval_*`, `consistency_*`, `summaries_*`, `errors_*` |
| [`icd10_gold.jsonl`](../datasets/icd10_gold.jsonl) | 15 diagnosis terms, one gold ICD-10-CM code each | `icd10_*` |
| [`grounding_maccrobat.jsonl`](../datasets/grounding_maccrobat.jsonl) | 40 injected facts on 10 MACCROBAT notes (20 keep, 20 reject) | `grounding_*` |

## Not committed

- `runs/`: per-note records of each quality run (`eval_<ts>.jsonl`), used by `--resume` and `errors`.
- the `.json` twins of the `eval_*`, `icd10_*`, `consistency_*` and `errors_*` reports; the `.md`
  files hold every number the README cites.
