"""Evaluation: quality, consistency, grounding and the saved test cases.

    python -m eval.evaluate quality      --dataset eval/datasets/labeled_mini.jsonl --icd10-mode rag --model <id>
    python -m eval.evaluate consistency  --n 10 --k 5 --model <id>
    python -m eval.evaluate grounding    (offline, no LLM)
    python -m eval.evaluate testcases    [TC01 TC11 ...]

Writes eval/reports/eval_<ts>, consistency_<ts> (.json + .md) or grounding_<ts>.json.
--sleep pauses between LLM runs (for a tokens-per-minute limit)."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from medextract.config import get_settings  # noqa: E402
from medextract.extraction import PROMPT_ID  # noqa: E402
from medextract.grounding import ground  # noqa: E402
from medextract.icd10.source import NlmOnlineSource  # noqa: E402
from medextract.llm import LLMError  # noqa: E402
from medextract.schemas import ExtractionFailed, LLMExtraction, Status, to_brief  # noqa: E402
from medextract.service import run  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets" / "labeled_mini.jsonl"
ADVERSARIAL = ROOT / "datasets" / "grounding_adversarial.jsonl"
REPORTS = ROOT / "reports"
CASES_FILE = ROOT.parent / "examples" / "test_cases.json"
LIST_FIELDS = ["symptoms", "diagnosis", "medical_history", "medications", "procedures"]
SCALAR_FIELDS = ["chief_complaint", "urgency", "follow_up"]


def load(path: Path) -> List[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def config(icd10_mode: str | None, model: str | None):
    return get_settings().model_copy(update={k: v for k, v in (("icd10_mode", icd10_mode), ("model", model)) if v})


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def rate(num: int, den: int) -> float | None:
    return round(num / den, 3) if den else None


# ---- quality ----

def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}


def _matches(term: str, others: set) -> bool:
    return any(term in o or o in term for o in others)


def quality(dataset: Path, icd10_mode: str | None, model: str | None, sleep: float):
    """Extraction P/R/F1 against gold terms, label-free checks, ICD-10 and urgency accuracy."""
    cfg = config(icd10_mode, model)
    checker = NlmOnlineSource()  # independent validity check of every emitted code
    valid: Dict[str, bool] = {}
    c = dict.fromkeys(["notes", "failed", "tp", "fp", "fn", "pred", "unsupported", "incoherent",
                       "first_pass", "repaired", "icd_tp", "icd_total", "icd_abstain", "icd_wrong",
                       "icd_emitted", "icd_invalid", "urg_ok", "urg_total"], 0)
    outputs: List[dict] = []
    for i, row in enumerate(load(dataset)):
        time.sleep(sleep if i else 0)
        gold = row.get("gold", {})
        try:
            resp = run(row["note"], cfg=cfg)
        except (LLMError, ExtractionFailed) as e:  # record and continue with the batch
            c["failed"] += 1
            outputs.append({"id": row.get("id"), "note": row["note"], "error": str(e)[:300]})
            print(f"  ! note {row.get('id')} failed: {str(e)[:120]}", file=sys.stderr)
            continue
        c["notes"] += 1
        c["unsupported"] += resp.meta.unsupported_dropped
        c["incoherent"] += resp.meta.incoherent_dropped
        c["first_pass"] += resp.meta.repair_attempts == 0
        c["repaired"] += resp.meta.repair_attempts > 0
        for x in (x for x in resp.icd10_codes if x.code):
            if x.code.upper() not in valid:
                valid[x.code.upper()] = checker.validate(x.code)
            c["icd_emitted"] += 1
            c["icd_invalid"] += not valid[x.code.upper()]
        outputs.append({"id": row.get("id"), "note": row["note"], "output": to_brief(resp),
                        "icd10": [x.model_dump() for x in resp.icd10_codes],
                        "repair_attempts": resp.meta.repair_attempts,
                        "unsupported_dropped": resp.meta.unsupported_dropped})

        pred = {s.text.lower() for s in resp.symptoms if s.status == Status.PRESENT}
        pred |= {d.text.lower() for d in resp.diagnosis} | {m.name.lower() for m in resp.medications}
        c["pred"] += len(pred)
        goldset = {t.lower() for key in ("symptoms_present", "diagnosis", "diagnosis_uncertain",
                                         "medical_history", "medications") for t in gold.get(key, [])}
        matched = {g for g in goldset if _matches(g, pred)}
        c["tp"] += len(matched)
        c["fn"] += len(goldset - matched)
        c["fp"] += len({p for p in pred if not _matches(p, goldset)})

        by_term = {x.source_term.lower(): x for x in resp.icd10_codes}
        for term, code in gold.get("icd10", {}).items():
            got = getattr(by_term.get(term.lower()), "code", None)
            c["icd_total"] += 1
            c["icd_abstain" if got is None else "icd_tp" if got.upper() == code.upper() else "icd_wrong"] += 1
        if "urgency" in gold:
            c["urg_total"] += 1
            c["urg_ok"] += resp.urgency == gold["urgency"]

    report = {
        "notes": c["notes"], "failed_notes": c["failed"], "prompt_version": PROMPT_ID,
        "model": cfg.model, "icd10_mode": cfg.icd10_mode, "dataset": str(dataset),
        "extraction": prf(c["tp"], c["fp"], c["fn"]),
        "unsupported_extraction_rate": round(c["unsupported"] / max(1, c["pred"]), 3),
        "incoherent_extraction_rate": round(c["incoherent"] / max(1, c["pred"]), 3),
        "schema_first_pass_validity": round(c["first_pass"] / max(1, c["notes"]), 3),
        "repair_rate": round(c["repaired"] / max(1, c["notes"]), 3),
        "icd10_top1_accuracy": rate(c["icd_tp"], c["icd_total"]),
        "icd10_abstention_rate": rate(c["icd_abstain"], c["icd_total"]),
        "icd10_wrong_code_rate": rate(c["icd_wrong"], c["icd_total"]),
        "icd10_invalid_code_rate": rate(c["icd_invalid"], c["icd_emitted"]),
        "icd10_codes_checked": c["icd_emitted"],
        "urgency_accuracy": rate(c["urg_ok"], c["urg_total"]),
    }
    return report, outputs


def write_quality(report: Dict, outputs: List[dict], command: str) -> Path:
    ts = stamp()
    (REPORTS / "runs").mkdir(parents=True, exist_ok=True)
    (REPORTS / "runs" / f"eval_{ts}.jsonl").write_text(
        "\n".join(json.dumps(o, ensure_ascii=False) for o in outputs) + "\n", encoding="utf-8")
    report = {"generated": ts, "command": command, **report}
    (REPORTS / f"eval_{ts}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    header = ("prompt_version", "model", "notes", "generated", "command", "dataset", "icd10_mode")
    md = ["# Eval report", "", f"- generated: {ts}", f"- command: `{command}`",
          f"- dataset: {report['dataset']}", f"- prompt_version: {report['prompt_version']}",
          f"- model: {report['model']}", f"- icd10_mode: {report['icd10_mode']}",
          f"- notes: {report['notes']}", "", "| metric | value |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in report.items() if k not in header]
    path = REPORTS / f"eval_{ts}.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


# ---- consistency ----

def _norm(v: Any) -> str:
    return " ".join(str(v).lower().split())


def _items(output: Dict[str, Any], field: str) -> frozenset:
    vals = output.get(field) or []
    if field == "medications":
        return frozenset("|".join(_norm(m.get(k) or "") for k in ("name", "dose", "frequency", "duration"))
                         for m in vals)
    return frozenset(_norm(v) for v in vals)


def jaccard(a: frozenset, b: frozenset) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def _pairwise(values: List[Any], sim) -> float:
    pairs = list(combinations(values, 2))
    return sum(sim(a, b) for a, b in pairs) / len(pairs) if pairs else 1.0


def note_consistency(outputs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Agreement across one note's K flat outputs."""
    fields = {f: _pairwise([_items(o, f) for o in outputs], jaccard) for f in LIST_FIELDS}
    for f in SCALAR_FIELDS:
        fields[f] = _pairwise([_norm(o[f]) if o.get(f) is not None else None for o in outputs],
                              lambda a, b: 1.0 if a == b else 0.0)
    codes = {frozenset(c["code"].upper() for c in o.get("icd10_codes") or [] if c.get("code"))
             for o in outputs}
    canon = {json.dumps(o, sort_keys=True) for o in outputs}
    return {"runs": len(outputs), "fields": fields, "icd10_same_codes": len(codes) == 1,
            "urgency_same": len({o.get("urgency") for o in outputs}) == 1,
            "identical": len(canon) == 1, "distinct_outputs": len(canon)}


def aggregate(per_note: List[Dict[str, Any]]) -> Dict[str, Any]:
    scored = [n for n in per_note if n.get("runs", 0) >= 2]
    if not scored:
        return {"notes_scored": 0}

    def mean(xs):
        return round(sum(xs) / len(xs), 3)

    return {
        "notes_scored": len(scored),
        "field_agreement": {f: mean([n["fields"][f] for n in scored]) for f in LIST_FIELDS + SCALAR_FIELDS},
        "icd10_code_set_agreement": mean([float(n["icd10_same_codes"]) for n in scored]),
        "urgency_agreement": mean([float(n["urgency_same"]) for n in scored]),
        "fully_identical_rate": mean([float(n["identical"]) for n in scored]),
    }


def consistency(n: int, k: int, model: str | None, sleep: float) -> Dict[str, Any]:
    """Run the first N labelled notes K times each (ICD-10 rag) and measure agreement."""
    cfg = config("rag", model)
    rows = load(DATASET)[:n]
    per_note, failures = [], 0
    for i, row in enumerate(rows):
        outputs, errors = [], []
        for j in range(k):
            try:
                outputs.append(to_brief(run(row["note"], cfg=cfg)))
            except (LLMError, ExtractionFailed) as e:
                failures += 1
                errors.append(re.sub(r"org_\w+", "org_***", str(e))[:300])
                print(f"  ! {row.get('id', i)} run {j + 1} failed: {str(e)[:120]}", file=sys.stderr)
            time.sleep(sleep)
        rec = {"id": row.get("id", i), "errors": errors}
        rec.update(note_consistency(outputs) if len(outputs) >= 2 else {"runs": len(outputs)})
        rec["outputs"] = outputs
        per_note.append(rec)
        print(f"[{rec['id']}] runs ok={len(outputs)}/{k} identical={rec.get('identical')}", file=sys.stderr)
    return {"dataset": str(DATASET), "model": cfg.model, "prompt_version": PROMPT_ID,
            "icd10_mode": cfg.icd10_mode, "n_notes": len(rows), "k_runs": k,
            "failed_runs": failures, "summary": aggregate(per_note), "per_note": per_note}


def write_consistency(result: Dict[str, Any], command: str) -> Path:
    ts = stamp()
    result = {"generated": ts, "command": command, **result}
    (REPORTS / f"consistency_{ts}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    s = result["summary"]
    md = ["# Consistency report", "", f"- generated: {ts}", f"- command: `{command}`",
          f"- dataset: {result['dataset']} (first {result['n_notes']} notes)",
          f"- model: {result['model']} · prompt: {result['prompt_version']} · icd10_mode: {result['icd10_mode']}",
          f"- runs per note (K): {result['k_runs']} · failed runs: {result['failed_runs']} · "
          f"notes scored: {s.get('notes_scored', 0)}", ""]
    if s.get("notes_scored"):
        md += ["| measure | value |", "|---|---|"]
        for f, v in s["field_agreement"].items():
            kind = "pairwise Jaccard" if f in LIST_FIELDS else "pairwise exact match"
            md.append(f"| {f} ({kind}) | {v:.3f} |")
        for key in ("icd10_code_set_agreement", "urgency_agreement", "fully_identical_rate"):
            md.append(f"| {key} | {s[key]:.3f} |")
        md += ["", "## Per note", "", "| id | ok runs | distinct outputs | same ICD-10 codes | same urgency |",
               "|---|---|---|---|---|"]
        md += [f"| {r['id']} | {r.get('runs', 0)} | {r.get('distinct_outputs', '-')} | "
               f"{r.get('icd10_same_codes', '-')} | {r.get('urgency_same', '-')} |" for r in result["per_note"]]
    path = REPORTS / f"consistency_{ts}.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


# ---- grounding ----

def grounding_report(dataset: Path = ADVERSARIAL) -> Dict:
    """Feed crafted model outputs to ground(): unsupported facts must go, supported ones stay."""
    cfg = get_settings()
    reject = kept_reject = keep = kept_keep = 0
    failures: List[str] = []
    for row in load(dataset):
        res = ground(row["note"], LLMExtraction.model_validate(row["injected"]),
                     cfg.fuzzy_grounding_threshold, min_coverage=cfg.coherence_min_coverage,
                     token_fuzz=cfg.coherence_token_fuzz).result
        survived = bool(res.chief_complaint) or any(
            (res.symptoms, res.diagnosis, res.medical_history, res.procedures, res.medications))
        if row["expected"] == "reject":
            reject, kept_reject = reject + 1, kept_reject + survived
            failures += [f"{row['id']}: FALSE ACCEPT (unsupported fact kept)"] if survived else []
        else:
            keep, kept_keep = keep + 1, kept_keep + survived
            failures += [] if survived else [f"{row['id']}: FALSE REJECT (supported fact dropped)"]
    return {"cases": reject + keep,
            "rejection_rate": round((reject - kept_reject) / max(1, reject), 3),
            "retention_rate": round(kept_keep / max(1, keep), 3),
            "false_accept": kept_reject, "false_reject": keep - kept_keep, "failures": failures}


# ---- test cases ----

def testcases(ids: List[str], sleep: float) -> None:
    """Re-run saved test cases through the live pipeline and overwrite their outputs."""
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    ids = ids or list(cases)
    missing = [i for i in ids if i not in cases]
    if missing:
        raise SystemExit(f"no test case {', '.join(missing)} in {CASES_FILE}")
    for i, case_id in enumerate(ids):
        time.sleep(sleep if i else 0)
        note = cases[case_id]["input"]
        resp = run(note)
        data = resp.model_dump(mode="json")
        data["flat"] = to_brief(resp)
        cases[case_id] = {"input": note, "output": data}
        CASES_FILE.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        fallback = [c["source_term"] for c in data["icd10_codes"] if "fallback:deterministic" in c["resolution_path"]]
        print(f"{case_id}: updated" + (f" (ICD-10 string-matching fallback: {fallback})" if fallback else ""))


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m eval.evaluate", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("quality", help="accuracy on the labelled notes")
    q.add_argument("--dataset", default=str(DATASET))
    q.add_argument("--icd10-mode", choices=["rag", "deterministic"])
    q.add_argument("--model")
    q.add_argument("--sleep", type=float, default=0.0)
    c = sub.add_parser("consistency", help="agreement over repeated runs")
    c.add_argument("--n", type=int, default=10, help="number of notes (first N)")
    c.add_argument("--k", type=int, default=5, help="runs per note")
    c.add_argument("--model")
    c.add_argument("--sleep", type=float, default=2.0)
    sub.add_parser("grounding", help="adversarial grounding set (offline)")
    t = sub.add_parser("testcases", help="regenerate examples/test_cases.json")
    t.add_argument("cases", nargs="*", help="case ids (default: all)")
    t.add_argument("--sleep", type=float, default=30.0)
    args = ap.parse_args()
    command = "python -m eval.evaluate " + " ".join(sys.argv[1:])
    REPORTS.mkdir(parents=True, exist_ok=True)

    if args.cmd == "quality":
        report, outputs = quality(Path(args.dataset), args.icd10_mode, args.model, args.sleep)
        print(json.dumps(report, indent=2))
        print(f"report written to {write_quality(report, outputs, command)}")
    elif args.cmd == "consistency":
        result = consistency(args.n, args.k, args.model, args.sleep)
        print(json.dumps(result["summary"], indent=2))
        print(f"report written to {write_consistency(result, command)}")
    elif args.cmd == "grounding":
        path, text = REPORTS / f"grounding_{stamp()}.json", json.dumps(grounding_report(), indent=2)
        path.write_text(text + "\n", encoding="utf-8")
        print(f"{text}\nreport written to {path}")
    else:
        testcases(args.cases, args.sleep)


if __name__ == "__main__":
    main()
