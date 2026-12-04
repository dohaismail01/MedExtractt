"""Evaluation harness.

Runs the full pipeline over a JSONL dataset and writes a timestamped JSON +
Markdown report to eval/reports/. Works with whichever real LLM provider is
configured, so the same command measures any model.

Two datasets:
* ``labeled_mini.jsonl`` (default): 30 hand-labelled notes -> extraction
  P/R/F1, ICD-10 accuracy, urgency accuracy, plus the label-free metrics.
* ``augmented_clinical_notes.jsonl``: 30 real case reports from HuggingFace
  ``AGBonnet/augmented-clinical-notes`` (build with
  ``python -m eval.prepare_hf_dataset``). No hand labels: label-free metrics plus
  ``reference_medications``, scored against GPT-4-written summaries.

Usage:
    python -m eval.run_eval --icd10-mode rag
    python -m eval.run_eval --dataset eval/datasets/augmented_clinical_notes.jsonl --icd10-mode rag
    python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --icd10-mode deterministic
    python -m eval.run_eval --dataset eval/datasets/labeled_mini.jsonl --model openai/gpt-oss-120b
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from medextract.brief import to_brief  # noqa: E402
from medextract.config import get_settings  # noqa: E402
from medextract.icd10.source import NlmOnlineSource  # noqa: E402
from medextract.llm.base import LLMError  # noqa: E402
from medextract.service import run  # noqa: E402
from medextract.schemas import ExtractionFailed, Status  # noqa: E402
from eval.metrics import Accumulator  # noqa: E402

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "datasets" / "labeled_mini.jsonl"
REPORTS = ROOT / "reports"


def load(path: Path) -> List[dict]:
    if not path.exists():
        raise SystemExit(
            f"dataset not found: {path}\n"
            "Build the AGBonnet set with:  python -m eval.prepare_hf_dataset"
        )
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _matches(g: str, preds: set) -> bool:
    return any(g in p or p in g for p in preds)


def score_reference(acc: Accumulator, pred_meds: set, ref: Dict) -> None:
    """Medication names against a model-written reference (see metrics.py).
    A predicted name is correct if it matches any named treatment; recall counts
    only treatments with a dose or frequency (drugs, not surgery or therapy)."""
    all_names = set(ref.get("medications", []))
    dosed = set(ref.get("medications_dosed", []))
    acc.ref_notes += 1
    acc.ref_fp += sum(1 for p in pred_meds if not _matches(p, all_names))
    hit = {d for d in dosed if _matches(d, pred_meds)}
    acc.ref_tp += len(hit)
    acc.ref_fn += len(dosed - hit)


def run_version(
    dataset: Path, prompt_version: str, limit: int | None = None,
    icd10_mode: str | None = None, model: str | None = None, pause_s: float = 0.0,
) -> tuple[Dict, List[dict]]:
    """Run the pipeline for one prompt version over the dataset.

    Returns ``(report, outputs)`` where ``outputs`` is the per-note record
    (note, flat JSON output, and run meta) so each prompt version's output can be
    saved and inspected, not just its aggregate metrics. ``pause_s`` sleeps
    between notes to stay under a provider's tokens-per-minute limit.
    """
    update: Dict[str, object] = {"prompt_version": prompt_version}
    if icd10_mode:
        update["icd10_mode"] = icd10_mode
    if model:
        update["model"] = model
    cfg = get_settings().model_copy(update=update)
    # Independent validity check for every emitted code (separate from the
    # validate_code step inside the pipeline, so the metric is not tautological).
    checker = NlmOnlineSource()
    valid_cache: Dict[str, bool] = {}
    rows = load(dataset)
    if limit:
        rows = rows[:limit]
    acc = Accumulator()
    outputs: List[dict] = []

    for i, row in enumerate(rows):
        if pause_s and i:
            time.sleep(pause_s)
        gold = row.get("gold", {})
        t0 = time.perf_counter()
        # A note that still fails after the client's retries (persistent rate
        # limit, or extraction that never validates) is recorded and skipped so
        # one bad note does not abort the whole batch.
        try:
            resp = run(row["note"], cfg=cfg)
        except (LLMError, ExtractionFailed) as e:
            acc.failed += 1
            outputs.append({"note": row["note"], "error": str(e)[:300]})
            print(f"  ! note {row.get('id', acc.notes + acc.failed)} failed: {str(e)[:120]}",
                  file=sys.stderr)
            continue
        latency = (time.perf_counter() - t0) * 1000
        acc.latencies_ms.append(latency)
        acc.notes += 1
        acc.unsupported += resp.meta.unsupported_dropped
        acc.incoherent += resp.meta.incoherent_dropped
        acc.first_pass_valid += 1 if resp.meta.repair_attempts == 0 else 0
        acc.repaired += 1 if resp.meta.repair_attempts > 0 else 0
        acc.tool_calls.append(resp.meta.icd10_tool_calls)

        for c in resp.icd10_codes:
            if c.code:
                key = c.code.upper()
                if key not in valid_cache:
                    valid_cache[key] = checker.validate(c.code)
                acc.icd_emitted += 1
                acc.icd_invalid += 0 if valid_cache[key] else 1

        outputs.append({
            "id": row.get("id"),
            "note": row["note"],
            "output": to_brief(resp),
            "icd10": [c.model_dump() for c in resp.icd10_codes],
            "repair_attempts": resp.meta.repair_attempts,
            "unsupported_dropped": resp.meta.unsupported_dropped,
            "latency_ms": round(latency, 1),
        })

        pred = {s.text.lower() for s in resp.symptoms if s.status == Status.PRESENT}
        pred |= {d.text.lower() for d in resp.diagnosis}
        pred |= {m.name.lower() for m in resp.medications}
        acc.pred_facts += len(pred)  # counted for every note, gold or not
        # P/R/F1 only where the note carries hand-labelled gold; other notes (e.g.
        # the AGBonnet set) still contribute the label-free metrics.
        if gold:
            goldset = set()
            for key in ("symptoms_present", "diagnosis", "diagnosis_uncertain",
                        "medical_history", "medications"):
                goldset |= {t.lower() for t in gold.get(key, [])}
            matched_g = {g for g in goldset if _matches(g, pred)}
            matched_p = {p for p in pred if _matches(p, goldset)}
            acc.tp += len(matched_g)
            acc.fn += len(goldset - matched_g)
            acc.fp += len(pred - matched_p)

        ref = row.get("reference")
        if ref:
            score_reference(acc, {m.name.lower() for m in resp.medications}, ref)

        gold_icd = gold.get("icd10", {})
        pred_icd = {c.source_term.lower(): c for c in resp.icd10_codes}
        for term, code in gold_icd.items():
            acc.icd_total += 1
            c = pred_icd.get(term.lower())
            if c is None or c.code is None:
                acc.icd_abstain += 1
            elif c.code.upper() == code.upper():
                acc.icd_tp += 1
            else:
                acc.icd_wrong += 1

        if "urgency" in gold:
            acc.urg_total += 1
            if resp.urgency == gold["urgency"]:
                acc.urg_correct += 1

    return acc.report(prompt_version, cfg.model, cfg.icd10_mode, str(dataset)), outputs


def evaluate(dataset: Path, prompt_version: str, limit: int | None = None,
             icd10_mode: str | None = None, model: str | None = None) -> Dict:
    report, _ = run_version(dataset, prompt_version, limit, icd10_mode, model)
    return report


def write_reports(report: Dict, command: str = "", outputs: List[dict] | None = None) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if outputs is not None:
        # per-note outputs (not tracked; see .gitignore) for error analysis
        runs = REPORTS / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        (runs / f"eval_{ts}.jsonl").write_text(
            "\n".join(json.dumps(o, ensure_ascii=False) for o in outputs) + "\n",
            encoding="utf-8")
    report = {"generated": ts, "command": command, **report}
    (REPORTS / f"eval_{ts}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = ["# Eval report", "", f"- generated: {ts}",
          f"- command: `{command}`" if command else "- command: (not recorded)",
          f"- dataset: {report.get('dataset', '')}",
          f"- prompt_version: {report['prompt_version']}",
          f"- model: {report['model']}",
          f"- icd10_mode: {report.get('icd10_mode', '')}",
          f"- notes: {report['notes']}", "",
          "| metric | value |", "|---|---|"]
    for k, v in report.items():
        if k in ("prompt_version", "model", "notes", "generated", "command",
                 "dataset", "icd10_mode"):
            continue
        md.append(f"| {k} | {v} |")
    md_path = REPORTS / f"eval_{ts}.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return md_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--prompt-version", default=get_settings().prompt_version)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--icd10-mode", choices=["rag", "deterministic"], default=None,
                    help="override MEDEXTRACT_ICD10_MODE for this run")
    ap.add_argument("--model", default=None, help="override MEDEXTRACT_MODEL for this run")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="seconds between notes (pacing for a tokens-per-minute limit)")
    args = ap.parse_args()
    report, outputs = run_version(Path(args.dataset), args.prompt_version, args.limit,
                                  args.icd10_mode, args.model, pause_s=args.sleep)
    print(json.dumps(report, indent=2))
    md = write_reports(report, "python -m eval.run_eval " + " ".join(sys.argv[1:]), outputs)
    print(f"\nreports written to {md.parent}")


if __name__ == "__main__":
    main()
