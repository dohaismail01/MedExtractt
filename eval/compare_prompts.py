"""Prompt-iteration comparison: extraction prompts V1 -> V2 -> V3 -> Final.

Runs the same notes through the pipeline once per extraction prompt version
(``MEDEXTRACT_PROMPT_VERSION``) and writes one table across versions to
``eval/reports/prompt_comparison_<timestamp>.{json,md}``. Per-note outputs go to
``eval/reports/runs/`` (not tracked).

    python -m eval.compare_prompts --dataset eval/datasets/labeled_mini.jsonl --n 10 \
        --model qwen/qwen3.8-27b

ICD-10 runs in ``deterministic`` mode by default: the comparison measures the
extraction prompt, so it skips the ICD-10 selection LLM calls to save tokens.
A real LLM is required (configured in .env).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from medextract.config import get_settings  # noqa: E402
from eval.run_eval import REPORTS, run_version  # noqa: E402

VERSIONS = ["v1", "v2", "v3", "final"]

# What each version changed (from src/medextract/prompts/CHANGELOG.md).
RATIONALE: Dict[str, str] = {
    "v1": "Baseline: extract-only, evidence required, status enum, output shape.",
    "v2": "Physician-facing role; each assertion status defined with trigger cues; "
          "tighter verbatim-evidence and 'when in doubt, leave it out' rules.",
    "v3": "Negation/uncertainty, medication-splitting, ambiguity and consistency "
          "rule blocks, plus a one-shot worked example.",
    "final": "Same substance as V3 reorganized into labelled sections; example ends "
             "with a populated follow_up.",
}


def _ext(key: str):
    return lambda r: r["extraction"][key] if r.get("extraction") else None


_METRICS = [
    ("precision", _ext("precision")),
    ("recall", _ext("recall")),
    ("F1", _ext("f1")),
    ("valid JSON on first try", lambda r: r["schema_first_pass_validity"]),
    ("repair rate", lambda r: r["repair_rate"]),
    ("facts dropped as unsupported", lambda r: r["unsupported_extraction_rate"]),
    ("facts dropped as incoherent", lambda r: r.get("incoherent_extraction_rate")),
    ("urgency accuracy", lambda r: r["urgency_accuracy"]),
    ("notes scored / failed", lambda r: f"{r['notes']} / {r.get('failed_notes', 0)}"),
]


def _fmt(v: object) -> str:
    return "—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eval/datasets/labeled_mini.jsonl")
    ap.add_argument("--versions", nargs="+", default=VERSIONS)
    ap.add_argument("--n", type=int, default=10, help="first N notes of the dataset")
    ap.add_argument("--model", default=None, help="override MEDEXTRACT_MODEL")
    ap.add_argument("--icd10-mode", choices=["rag", "deterministic"], default="deterministic")
    ap.add_argument("--sleep", type=float, default=4.0,
                    help="seconds between notes (Groq free tier: 8K tokens/minute)")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runs = REPORTS / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    reports: Dict[str, Dict] = {}
    for v in args.versions:
        report, outputs = run_version(dataset, v, args.n, args.icd10_mode, args.model,
                                      pause_s=args.sleep)
        reports[v] = report
        (runs / f"prompt_comparison_{ts}_{v}.jsonl").write_text(
            "\n".join(json.dumps(o, ensure_ascii=False) for o in outputs) + "\n",
            encoding="utf-8")
        f1 = _ext("f1")(report)
        print(f"[{v}] scored={report['notes']} failed={report.get('failed_notes', 0)} F1={_fmt(f1)}")

    command = "python -m eval.compare_prompts " + " ".join(sys.argv[1:])
    model = args.model or get_settings().model
    versions = list(reports)
    md: List[str] = [
        "# Prompt comparison (extraction prompt V1 -> V2 -> V3 -> Final)", "",
        f"- generated: {ts}",
        f"- command: `{command}`",
        f"- dataset: `{dataset}` (first {args.n} notes)",
        f"- model: `{model}` · temperature 0 · icd10_mode: {args.icd10_mode}",
        "", "| metric | " + " | ".join(versions) + " |",
        "|---|" + "|".join(["---"] * len(versions)) + "|",
    ]
    for label, acc in _METRICS:
        md.append(f"| {label} | " + " | ".join(_fmt(acc(reports[v])) for v in versions) + " |")
    md += ["", "## What changed", ""]
    for v in versions:
        md.append(f"- **{v}** — {RATIONALE.get(v, '')}")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"prompt_comparison_{ts}.json").write_text(
        json.dumps({"generated": ts, "command": command, "dataset": str(dataset),
                    "n": args.n, "model": model, "icd10_mode": args.icd10_mode,
                    "reports": reports}, indent=2), encoding="utf-8")
    md_path = REPORTS / f"prompt_comparison_{ts}.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nwritten: {md_path}")


if __name__ == "__main__":
    main()
