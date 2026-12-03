# Prompts

| File | Used by | Purpose |
|---|---|---|
| `extraction_final.md` | `pipeline/extract.py` (default) | Note → JSON facts (`{text, status, evidence}`) |
| `extraction_v1.md`, `_v2.md`, `_v3.md` | `pipeline/extract.py` when `MEDEXTRACT_PROMPT_VERSION=v1`/`v2`/`v3` | Earlier versions, kept for the prompt comparison |
| `repair.md` | `pipeline/repair.py` | Fix output that failed schema validation |
| `icd10_select.md` | `icd10/agent.py` (RAG mode) | Pick one retrieved ICD-10-CM candidate, or none |

How the prompts fit into the system and what each version changed:
[docs/REPORT.md §5.1](../../../docs/REPORT.md#51-prompt-engineering).
Comparison report: not yet recorded (Groq daily limit); see docs/EVALUATION.md for the command.

---

## Extraction prompt

### V1 — baseline (`extraction_v1.md`)
Added: extract-only, evidence required, status list, missing-value rules, output shape.
Failed on: statuses were listed but not defined, so negation and history were
mislabelled; dose and frequency were merged; with no example, the output shape
drifted and prose appeared around the JSON.

### V2 — statuses defined (`extraction_v2.md`)
Added: physician-facing role; each status defined with trigger words ("denies",
"h/o", "mother", "possible"); stricter "when in doubt, leave it out" and
verbatim-evidence rules.
Still failed on: denied findings sometimes dropped instead of kept as `negated`;
medications under-split, invented frequencies; symptom vs diagnosis placement
varied; no worked example.

### V3 — rule blocks + worked example (`extraction_v3.md`)
Added: negation/uncertainty, medication, ambiguity and consistency rule blocks
(lowercase, no duplicates); a one-shot example with a negated finding and a
split medication. Targets the V2 failures.

### Final (`extraction_final.md`) — in use
Same rules as V3, reorganised into labelled sections (role, explicit-only,
verbatim evidence, status, negation, medications, ambiguity, missing values,
consistency, scope). The example ends with a populated `follow_up`. Labelled
sections make each rule checkable on its own.

---

## ICD-10 selection prompt (`icd10_select.md`)

### v2 (2026-12-03) — in use
Added: the other coded conditions from the same note (diagnosis and history
terms, never symptoms) and a rule to prefer a candidate whose description names
one of them (a combination code).
Why: with qwen3.8-27b, TC11 ("type 2 diabetes mellitus with hyperglycemia") was
extracted as two diagnoses and coded E11.9 + R73.9, although E11.65 was in both
candidate lists. When two terms get the same code, the second entry's
`resolution_path` ends with `shared_code_with:<term>`.

### v1 (2026-12-02)
Inputs: the term, its status, its evidence span and the numbered top-k NLM
candidates. Output: `{"index": <int|null>, "confidence": <0-1>, "reason": "..."}`.
- Closed choice: the model returns an index, so it cannot name a code that was
  not retrieved. A `code` field that differs from the candidate at that index is
  rejected.
- Specificity: the most specific candidate the evidence supports; "unspecified"
  when the evidence gives no detail.
- `null` ("none fits") is allowed and leads to abstention.
- Only the term, status and evidence span are sent, never the full note (v2 also
  sends the other condition terms).
