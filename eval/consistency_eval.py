"""Run-to-run consistency of the full pipeline (brief item 5: CONSISTENCY).

Takes N notes and runs each through the full pipeline K times with identical
settings (temperature 0, same prompt, same ICD-10 mode). A hosted LLM is not
guaranteed to be deterministic even at temperature 0, so this measures how much
the *final, validated* output actually varies:

* per-field agreement - mean pairwise Jaccard across the K runs for list fields
  (symptoms, diagnosis, medical_history, medications, procedures), exact match
  for scalars (chief_complaint, urgency, follow_up);
* ICD-10 code agreement - share of notes whose set of non-null codes is the same
  in all K runs (plus mean pairwise Jaccard of those sets);
* urgency agreement - share of notes with the same urgency in all K runs;
* full-output identity - share of notes whose whole flat output is identical in
  all K runs (also reported ignoring the ICD-10 confidence numbers).

Usage:
    python -m eval.consistency_eval                       # 10 notes x 5 runs, rag
    python -m eval.consistency_eval --n 10 --k 5 --icd10-mode deterministic
    python -m eval.consistency_eval --dataset eval/datasets/labeled_mini.jsonl --sleep 3

Writes eval/reports/consistency_<timestamp>.{json,md}. Calls are paced with
--sleep between runs; 429s are handled by the LLM client's retry/backoff.
Requires a real LLM configured via env (see .env.example).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "datasets" / "labeled_mini.jsonl"
REPORTS = ROOT / "reports"

LIST_FIELDS = ["symptoms", "diagnosis", "medical_history", "medications", "procedures"]
SCALAR_FIELDS = ["chief_complaint", "urgency", "follow_up"]


# --------------------------------------------------------------------- metrics
def _norm(v: Any) -> str:
    return " ".join(str(v).lower().split())


def _items(output: Dict[str, Any], field: str) -> frozenset:
    vals = output.get(field) or []
    if field == "medications":
        return frozenset(
            "|".join(_norm(m.get(k) or "") for k in ("name", "dose", "frequency", "duration"))
            for m in vals
        )
    return frozenset(_norm(v) for v in vals)


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def icd10_codes(output: Dict[str, Any]) -> frozenset:
    return frozenset(c["code"].upper() for c in output.get("icd10_codes") or [] if c.get("code"))


def _pairwise(values: Sequence[Any], sim) -> float:
    pairs = list(combinations(values, 2))
    if not pairs:
        return 1.0
    return sum(sim(a, b) for a, b in pairs) / len(pairs)


def field_agreement(outputs: List[Dict[str, Any]]) -> Dict[str, float]:
    """Mean pairwise agreement per field across the K outputs of one note."""
    out: Dict[str, float] = {}
    for f in LIST_FIELDS:
        out[f] = _pairwise([_items(o, f) for o in outputs], jaccard)
    for f in SCALAR_FIELDS:
        out[f] = _pairwise([_norm(o.get(f)) if o.get(f) is not None else None
                            for o in outputs], lambda a, b: 1.0 if a == b else 0.0)
    return out


def _strip_icd_conf(o: Dict[str, Any]) -> Dict[str, Any]:
    o = dict(o)
    o["icd10_codes"] = [{k: v for k, v in c.items() if k != "confidence"}
                        for c in o.get("icd10_codes") or []]
    return o


def note_consistency(outputs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """All consistency measures for one note's K successful outputs."""
    codes = [icd10_codes(o) for o in outputs]
    canon = [json.dumps(o, sort_keys=True) for o in outputs]
    canon_nc = [json.dumps(_strip_icd_conf(o), sort_keys=True) for o in outputs]
    return {
        "runs": len(outputs),
        "fields": field_agreement(outputs),
        "icd10_same_codes": len(set(codes)) == 1,
        "icd10_pairwise_jaccard": _pairwise(codes, jaccard),
        "urgency_same": len({o.get("urgency") for o in outputs}) == 1,
        "identical": len(set(canon)) == 1,
        "identical_ignoring_icd10_confidence": len(set(canon_nc)) == 1,
        "distinct_outputs": len(set(canon)),
    }


def aggregate(per_note: List[Dict[str, Any]]) -> Dict[str, Any]:
    scored = [n for n in per_note if n.get("runs", 0) >= 2]
    if not scored:
        return {"notes_scored": 0}

    def mean(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 3)

    fields = {f: mean([n["fields"][f] for n in scored]) for f in LIST_FIELDS + SCALAR_FIELDS}
    return {
        "notes_scored": len(scored),
        "field_agreement": fields,
        "mean_list_field_jaccard": mean([fields[f] for f in LIST_FIELDS]),
        "icd10_code_set_agreement": mean([1.0 if n["icd10_same_codes"] else 0.0 for n in scored]),
        "icd10_mean_pairwise_jaccard": mean([n["icd10_pairwise_jaccard"] for n in scored]),
        "urgency_agreement": mean([1.0 if n["urgency_same"] else 0.0 for n in scored]),
        "fully_identical_rate": mean([1.0 if n["identical"] else 0.0 for n in scored]),
        "identical_ignoring_icd10_confidence_rate": mean(
            [1.0 if n["identical_ignoring_icd10_confidence"] else 0.0 for n in scored]),
    }


# ---------------------------------------------------------------------- runner
def run(dataset: Path, n: int, k: int, icd10_mode: Optional[str], sleep: float,
        model: Optional[str] = None) -> Dict[str, Any]:
    from medextract.brief import to_brief
    from medextract.config import get_settings
    from medextract.llm.base import LLMError
    from medextract.orchestrator import run as run_pipeline
    from medextract.schemas import ExtractionFailed

    update: Dict[str, Any] = {}
    if icd10_mode:
        update["icd10_mode"] = icd10_mode
    if model:
        update["model"] = model
    cfg = get_settings().model_copy(update=update)
    rows = [json.loads(l) for l in dataset.read_text(encoding="utf-8").splitlines() if l.strip()][:n]

    per_note: List[Dict[str, Any]] = []
    failures = 0
    latencies: List[float] = []
    for i, row in enumerate(rows):
        outputs: List[Dict[str, Any]] = []
        errors: List[str] = []
        for j in range(k):
            t0 = time.perf_counter()
            try:
                resp = run_pipeline(row["note"], cfg=cfg)
                outputs.append(to_brief(resp))
                latencies.append((time.perf_counter() - t0) * 1000)
            except (LLMError, ExtractionFailed) as e:
                failures += 1
                errors.append(re.sub(r"org_\w+", "org_<redacted>", str(e))[:300])
                print(f"  ! {row.get('id', i)} run {j + 1} failed: {str(e)[:120]}", file=sys.stderr)
            if sleep:
                time.sleep(sleep)
        rec: Dict[str, Any] = {"id": row.get("id", i), "errors": errors}
        if len(outputs) >= 2:
            rec.update(note_consistency(outputs))
        else:
            rec["runs"] = len(outputs)
        rec["outputs"] = outputs
        per_note.append(rec)
        print(f"[{rec['id']}] runs ok={len(outputs)}/{k} identical={rec.get('identical')}",
              file=sys.stderr)

    lat = sorted(latencies)
    return {
        "dataset": str(dataset),
        "model": cfg.model,
        "prompt_version": cfg.prompt_version,
        "icd10_mode": cfg.icd10_mode,
        "n_notes": len(rows),
        "k_runs": k,
        "failed_runs": failures,
        "latency_ms_p50": round(lat[len(lat) // 2], 1) if lat else None,
        "summary": aggregate(per_note),
        "per_note": per_note,
    }


def write(result: Dict[str, Any], command: str) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result = {"generated": ts, "command": command, **result}
    (REPORTS / f"consistency_{ts}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    s = result["summary"]
    md = [
        "# Consistency report", "",
        f"- generated: {ts}",
        f"- command: `{command}`",
        f"- dataset: {result['dataset']} (first {result['n_notes']} notes)",
        f"- model: {result['model']} · prompt: {result['prompt_version']} · "
        f"icd10_mode: {result['icd10_mode']}",
        f"- runs per note (K): {result['k_runs']} · failed runs: {result['failed_runs']} · "
        f"notes scored: {s.get('notes_scored', 0)}",
        "",
    ]
    if s.get("notes_scored"):
        md += ["| measure | value |", "|---|---|"]
        for f, v in s["field_agreement"].items():
            kind = "pairwise Jaccard" if f in LIST_FIELDS else "pairwise exact match"
            md.append(f"| {f} ({kind}) | {v:.3f} |")
        for key in ("mean_list_field_jaccard", "icd10_code_set_agreement",
                    "icd10_mean_pairwise_jaccard", "urgency_agreement",
                    "fully_identical_rate", "identical_ignoring_icd10_confidence_rate"):
            md.append(f"| {key} | {s[key]:.3f} |")
        md += ["", "## Per note", "", "| id | ok runs | distinct outputs | same ICD-10 codes | same urgency |",
               "|---|---|---|---|---|"]
        for n in result["per_note"]:
            md.append(f"| {n['id']} | {n.get('runs', 0)} | {n.get('distinct_outputs', '-')} | "
                      f"{n.get('icd10_same_codes', '-')} | {n.get('urgency_same', '-')} |")
    md_path = REPORTS / f"consistency_{ts}.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return md_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--n", type=int, default=10, help="number of notes (first N)")
    ap.add_argument("--k", type=int, default=5, help="runs per note")
    ap.add_argument("--icd10-mode", choices=["rag", "deterministic"], default="rag")
    ap.add_argument("--model", default=None, help="override MEDEXTRACT_MODEL")
    ap.add_argument("--sleep", type=float, default=2.0,
                    help="seconds to wait between pipeline runs (rate-limit pacing)")
    args = ap.parse_args()
    result = run(Path(args.dataset), args.n, args.k, args.icd10_mode, args.sleep, args.model)
    print(json.dumps(result["summary"], indent=2))
    md = write(result, "python -m eval.consistency_eval " + " ".join(sys.argv[1:]))
    print(f"\nreport written to {md}")


if __name__ == "__main__":
    main()
