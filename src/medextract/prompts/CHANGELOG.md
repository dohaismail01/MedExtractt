# Prompts

| File | Used by | Purpose |
|---|---|---|
| `extraction_final.md` | `pipeline/extract.py` (default) | Clinical note → LLM-facing JSON (`{text, status, evidence}` facts) |
| `extraction_v1.md`, `_v2.md`, `_v3.md` | `pipeline/extract.py` when `MEDEXTRACT_PROMPT_VERSION=v1`/`v2`/`v3` | Earlier drafts, kept for the prompt comparison |
| `repair.md` | `pipeline/repair.py` | Bounded re-prompt when the output fails schema validation |
| `icd10_select.md` | `icd10/agent.py` (RAG mode) | Pick one retrieved ICD-10-CM candidate, or none |

The final extraction prompt is the one in use. V1–V3 are kept so the iteration
can be re-run and compared:
`python -m eval.compare_prompts --dataset eval/datasets/labeled_mini.jsonl --n 10 --model qwen/qwen3.8-27b`
(results: PROMPT_REPORT_LINK).

## Extraction prompt versions

### V1 — baseline (`extraction_v1.md`)
Minimal instructions: extract-only, evidence required, status enum, missing-value
rules, output shape.
Failed on: status listed but not defined, so negation and history were
mislabelled; dose and frequency merged into one field; no example, so the output
shape drifted and prose appeared around the JSON.

### V2 — assertion status defined (`extraction_v2.md`)
Adds a physician-facing role, defines each status with trigger cues, and tightens
the "when in doubt, leave it out" and verbatim-evidence rules.
Still failed on: denied findings sometimes dropped instead of emitted as
`negated`; medications under-split, invented frequencies; inconsistent
symptom-vs-diagnosis placement; no worked example.

### V3 — stronger constraints + worked example (`extraction_v3.md`)
Adds negation/uncertainty, medication, ambiguity and consistency rule blocks, and a
one-shot worked example (a negated finding and a split medication). Targets the V2
failures directly.

### Final (`extraction_final.md`)
Same substance as V3, reorganized into labelled sections (one per rule), with the
worked example ending in a populated `follow_up`. Described below.

---

# Extraction prompt — `extraction_final.md`

The prompt is organized as labelled sections, one per rule the model must follow:
role, explicit-information-only, no-hallucination (verbatim evidence is
mandatory), assertion status, negation, medication rules, ambiguity,
missing-value rules, consistency, and scope — followed by a one-shot worked
example that includes a negated finding, a split medication and a populated
`follow_up`.

**Why it looks like this (lessons from earlier drafts)**
- *Status defined, not just listed.* A bare status enum led to negated and
  historical findings being mislabelled; each status now has trigger cues
  ("denies", "h/o", "mother", "possible").
- *Denied findings are kept as `negated`, never dropped or listed as present.*
  Earlier drafts sometimes dropped them entirely.
- *Medication field splitting.* Without explicit rules, dose and frequency were
  merged into one field and frequencies were sometimes invented.
- *Worked example.* Without one, the output shape drifted and prose appeared
  around the JSON.
- *Consistency rules* (lowercasing, deduplication, uniform application) reduce
  record-to-record variance.
- *Labelled sections* make every rule individually checkable rather than prose
  the model can skim.

Measured behaviour of this prompt (P/R/F1, schema first-pass validity, repair
rate, run-to-run consistency) is in the README's
[Evaluation](../../../README.md#evaluation) section.

---

# ICD-10 selection prompt — `icd10_select.md`

## icd10_select v2 (2026-12-03)
Adds the other codeable conditions from the same note (diagnosis + history
terms, never symptoms) as an input, and a rule to prefer a candidate whose
description names one of them (a combination code).

Why: with qwen3.8-27b, TC11 ("type 2 diabetes mellitus with hyperglycemia") was
extracted as two diagnoses. Each was coded in isolation, giving E11.9 + R73.9,
although E11.65 ("Type 2 diabetes mellitus with hyperglycemia") was in both
candidate lists. When two terms resolve to the same code, the second entry's
`resolution_path` ends with `shared_code_with:<term>`.

## icd10_select v1 (2026-12-02)
New prompt for the RAG step of the ICD-10 stage (retrieve → LLM select →
validate). Inputs: the validated diagnosis term, its assertion status, its
evidence span from the note, and the numbered top-k NLM candidates (code +
description). Output: `{"index": <int|null>, "confidence": <0-1>, "reason": "..."}`.

Design choices:
- **Closed choice.** The model returns an index into the list, not a code, so it
  cannot introduce a code that was not retrieved. The code checks the index range,
  rejects any `code` the model adds that differs from the candidate at its index,
  and re-validates the pick against NLM.
- **Specificity rules.** Prefer the most specific candidate the evidence supports
  (type, laterality, acuity, complication); do not go more specific than the
  evidence; fall back to "unspecified" when the evidence gives no detail.
- **Explicit null.** "None fits" is a valid answer and leads to abstention
  (`code: null`, `needs_review: true`), as does confidence below
  `MEDEXTRACT_ICD10_MIN_CONF` (default 0.6).
- Only the term, status and evidence span are sent — never the full note (v2 also
  sends the other condition terms, not their text).
