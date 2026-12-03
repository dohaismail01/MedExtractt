# Prompts

| File | Used by | Purpose |
|---|---|---|
| `extraction_final.md` | `pipeline/extract.py` | Note → JSON facts (`{text, status, evidence}`) |
| `repair.md` | `pipeline/repair.py` | Fix output that failed schema validation |
| `icd10_select.md` | `icd10/coder.py` (RAG mode) | Pick one retrieved ICD-10-CM candidate, or none |

How the prompts fit into the system:
[docs/REPORT.md §5.1](../../../docs/REPORT.md#51-prompt-engineering).

---

## Extraction prompt (`extraction_final.md`)

Labelled sections, one per rule: role, explicit facts only, verbatim evidence,
assertion status, negation, medication fields, ambiguity, missing values,
consistency and scope; then the output schema and one worked example (a negated
finding, a split medication, a populated `follow_up`).

It was written iteratively. Earlier drafts were not kept; what they taught:
- Statuses listed without definitions → negation and history mislabelled. Each
  status now has trigger words ("denies", "h/o", "mother", "possible").
- Denied findings were sometimes dropped → they are kept as `negated`.
- Dose and frequency were merged and frequencies invented → explicit
  medication-field rules.
- Without an example the output shape drifted and prose appeared around the
  JSON → one worked example.
- Consistency rules (lowercase, no duplicates) reduce record-to-record variation.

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
