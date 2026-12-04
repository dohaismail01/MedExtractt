"""Evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = int(round((pct / 100.0) * (len(s) - 1)))
    return s[k]


@dataclass
class Accumulator:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    pred_facts: int = 0  # predicted facts across ALL notes (gold or not)
    icd_tp: int = 0
    icd_total: int = 0
    icd_abstain: int = 0
    icd_invalid: int = 0   # emitted codes that fail an independent NLM lookup
    icd_emitted: int = 0   # non-null codes emitted for gold-labelled terms
    icd_wrong: int = 0     # emitted, valid-looking, but != gold code
    # Medication names vs a model-written reference (not hand gold), e.g. the
    # GPT-4 summaries of AGBonnet/augmented-clinical-notes. Kept apart from tp/fp/fn.
    ref_tp: int = 0
    ref_fp: int = 0
    ref_fn: int = 0
    ref_notes: int = 0
    urg_correct: int = 0
    urg_total: int = 0
    unsupported: int = 0
    incoherent: int = 0
    first_pass_valid: int = 0
    repaired: int = 0
    notes: int = 0
    failed: int = 0  # notes that errored out (e.g. persistent rate limit) and were skipped
    latencies_ms: List[float] = field(default_factory=list)
    tool_calls: List[int] = field(default_factory=list)

    def report(self, prompt_version: str, model: str, icd10_mode: str = "",
               dataset: str = "") -> Dict:
        graded = self.tp + self.fp + self.fn
        return {
            "notes": self.notes,
            "failed_notes": self.failed,
            "prompt_version": prompt_version,
            "model": model,
            "icd10_mode": icd10_mode,
            "dataset": dataset,
            # None when the dataset has no gold labels (e.g. the AGBonnet set):
            # P/R/F1 cannot be computed, but the label-free metrics below still can.
            "extraction": prf(self.tp, self.fp, self.fn) if graded else None,
            # Precision: our medication names vs every named treatment in the
            # reference. Recall: reference treatments with a dose or frequency.
            "reference_medications": (
                prf(self.ref_tp, self.ref_fp, self.ref_fn) if self.ref_notes else None
            ),
            "reference_notes": self.ref_notes,
            "unsupported_extraction_rate": round(self.unsupported / max(1, self.pred_facts), 3),
            "incoherent_extraction_rate": round(self.incoherent / max(1, self.pred_facts), 3),
            "schema_first_pass_validity": round(self.first_pass_valid / max(1, self.notes), 3),
            "repair_rate": round(self.repaired / max(1, self.notes), 3),
            "icd10_top1_accuracy": round(self.icd_tp / self.icd_total, 3) if self.icd_total else None,
            "icd10_abstention_rate": round(self.icd_abstain / self.icd_total, 3) if self.icd_total else None,
            # share of gold-labelled terms that got a non-null code that is not the gold code
            "icd10_wrong_code_rate": round(self.icd_wrong / self.icd_total, 3) if self.icd_total else None,
            # share of ALL emitted non-null codes that fail an independent NLM lookup
            "icd10_invalid_code_rate": round(self.icd_invalid / self.icd_emitted, 3) if self.icd_emitted else None,
            "icd10_codes_checked": self.icd_emitted,
            "urgency_accuracy": round(self.urg_correct / self.urg_total, 3) if self.urg_total else None,
            "latency_ms_p50": round(percentile(self.latencies_ms, 50), 1),
            "latency_ms_p95": round(percentile(self.latencies_ms, 95), 1),
            "mean_icd10_tool_calls": round(sum(self.tool_calls) / len(self.tool_calls), 2) if self.tool_calls else 0,
        }
