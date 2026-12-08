"""Evaluation on MACCROBAT case reports: quality, consistency, ICD-10, grounding, error
analysis and the saved test cases.

    python -m eval.evaluate quality      [--dataset eval/datasets/maccrobat_30.jsonl] --icd10-mode deterministic
                                         [--model <id>] [--base-url <url> --api-key-env <VAR>] [--no-fallback]
                                         [--limit N] [--only ID,ID] [--resume eval/reports/runs/eval_<ts>.jsonl]
    python -m eval.evaluate consistency  --n 10 --k 5 --icd10-mode deterministic --no-fallback
    python -m eval.evaluate icd10        --mode rag|deterministic [--rewrite on|off] [--generic-probe on|off] --no-fallback
                                         (eval/datasets/icd10_gold.jsonl)
    python -m eval.evaluate summaries    [--dataset eval/datasets/maccrobat_30.jsonl] [--offset K] [--limit N]
                                         --no-fallback
    python -m eval.evaluate grounding    (offline: eval/datasets/grounding_maccrobat.jsonl)
    python -m eval.evaluate recheck-summaries --report eval/reports/summaries_<ts>.json   (offline)
    python -m eval.evaluate errors       --run eval/reports/runs/eval_<ts>.jsonl   (offline)
    python -m eval.evaluate testcases    [TC01 TC11 ...]
    python -m eval.evaluate build-maccrobat | build-grounding   (rebuild the datasets)

Writes eval/reports/{eval,consistency,icd10,summaries,recheck,grounding,errors}_<ts>.md (+ .json).
--sleep pauses between LLM runs (for a requests-per-minute limit).

Providers: the primary from .env, or --base-url/--api-key-env (then .env's extra body
is not sent: it is provider-specific). The fallback provider from .env is used only by
`quality` (switching between notes, never inside one) and `testcases`; consistency and
icd10 and summaries never use it. A per-minute HTTP 429 is retried with backoff on the same provider;
an unrecovered 429 with no fallback stops the run (per-note records are kept for
--resume). Every report records the provider host and the model that answered."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from medextract.config import env_value, get_settings  # noqa: E402
from medextract.extraction import PROMPT_ID  # noqa: E402
from medextract.grounding import ground  # noqa: E402
from medextract.icd10.coder import Icd10Coder  # noqa: E402
from medextract.icd10.source import Icd10Tools, NlmOnlineSource  # noqa: E402
from medextract.llm import LLMError, get_client  # noqa: E402
from medextract.schemas import ExtractionFailed, LLMExtraction, Status, to_brief  # noqa: E402
from medextract.service import run  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets" / "maccrobat_30.jsonl"
GROUNDING_SET = ROOT / "datasets" / "grounding_maccrobat.jsonl"
ICD10_GOLD = ROOT / "datasets" / "icd10_gold.jsonl"
REPORTS = ROOT / "reports"
CASES_FILE = ROOT.parent / "examples" / "test_cases.json"
LIST_FIELDS = ["symptoms", "diagnosis", "medical_history", "medications", "procedures"]
SCALAR_FIELDS = ["chief_complaint", "urgency", "follow_up"]
SWITCH_ON = {413, 429, 500, 502, 503, 504}  # failures after which the fallback provider may take over


def load(path: Path) -> List[dict]:
    """Dataset rows; a leading {"_meta": ...} line (source and licence note) is skipped."""
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if "_meta" not in r]


def host(url: str) -> str:
    """Host part of a base URL (what reports record as the provider)."""
    return urlparse(url or "").netloc or (url or "")


def config(icd10_mode: str | None = None, model: str | None = None, base_url: str | None = None,
           api_key_env: str | None = None, fallback: bool = False):
    """Settings for an eval run: the primary provider (or --base-url / --api-key-env, without
    .env's provider-specific extra body), and the fallback provider only if `fallback`."""
    s = get_settings()
    up: Dict[str, Any] = {k: v for k, v in (("icd10_mode", icd10_mode), ("model", model)) if v}
    if base_url:
        up.update(llm_base_url=base_url, llm_extra_body={})
    if api_key_env:
        key = env_value(api_key_env)
        if not key:
            raise SystemExit(f"{api_key_env} is not set (environment or .env)")
        up["llm_api_key"] = key
    if not fallback or base_url:  # a fallback only backs up the configured primary
        up["fallback_base_url"] = ""
    return s.model_copy(update=up)


def fallback_config(cfg):
    """The fallback provider as a primary-only configuration, or None."""
    if not cfg.has_fallback:
        return None
    return cfg.model_copy(update={"llm_base_url": cfg.fallback_base_url, "model": cfg.fallback_model,
                                  "llm_api_key": env_value(cfg.fallback_api_key_env),
                                  "llm_extra_body": dict(cfg.fallback_extra_body), "fallback_base_url": ""})


class RateLimitStop(SystemExit):
    """HTTP 429 that the run cannot get past: it stops instead of retrying in a loop."""


def stop_on_rate_limit(e: Exception, where: str) -> None:
    """Stop the whole run on HTTP 429 instead of recording a failed note."""
    if isinstance(e, LLMError) and e.status == 429:
        kind = "daily limit" if getattr(e, "daily_limit", False) else "rate limit"
        raise RateLimitStop(f"HTTP 429 ({kind}) at {where}: stopped.")


def daily_budget(cfg) -> int | None:
    """Free-model requests left today, from OpenRouter's GET /key; None for other providers."""
    if "openrouter.ai" not in (cfg.llm_base_url or ""):
        return None
    import httpx

    r = httpx.get(cfg.llm_base_url.rstrip("/") + "/key",
                  headers={"Authorization": f"Bearer {cfg.llm_api_key}"}, timeout=30)
    if r.status_code != 200:
        raise SystemExit(f"OpenRouter GET /key answered HTTP {r.status_code}; not starting the run")
    data = r.json().get("data") or {}
    left = data.get("free_model_daily_requests")
    if isinstance(left, dict):
        left = left.get("remaining")
    if isinstance(left, bool) or not isinstance(left, (int, float)):
        raise SystemExit("OpenRouter GET /key has no free_model_daily_requests count; fields: "
                         + ", ".join(sorted(data)))
    return int(left)


def require_budget(cfg, needed: int, what: str) -> None:
    """On an OpenRouter primary, refuse to start a run that cannot finish within today's
    free-model requests."""
    left = daily_budget(cfg)
    if left is None:
        return
    print(f"OpenRouter free-model requests left today: {left}; {what} needs at least {needed}",
          file=sys.stderr)
    if left < needed:
        raise SystemExit(f"not starting {what}: {left} requests left today, at least {needed} needed")


def rel(path: Path) -> str:
    """Repo-relative path with forward slashes, for reports."""
    try:
        return Path(path).resolve().relative_to(ROOT.parent).as_posix()
    except ValueError:
        return str(path)


def stamp() -> str:
    """UTC timestamp used in report file names."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def rate(num: int, den: int) -> float | None:
    """num/den rounded to 3 places, or None when den is 0."""
    return round(num / den, 3) if den else None


def provider_line(cfg) -> str:
    """"host · model" line for report headers."""
    return f"{host(cfg.llm_base_url)} · {cfg.model}"


# ---- quality ----

def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    """Precision, recall and F1 from counts (0.0 when undefined)."""
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}


def _matches(term: str, others: set) -> bool:
    """Lenient match: the term contains, or is contained in, one of ``others``."""
    return any(term in o or o in term for o in others)


# Gold keys scored for each output field (a field missing from a note's gold counts as empty).
GOLD_KEYS = {"symptoms": ("symptoms_present",), "diagnosis": ("diagnosis", "diagnosis_uncertain"),
             "medical_history": ("medical_history",), "medications": ("medications",),
             "procedures": ("procedures",)}
STRICT = "procedures_strict"  # when a note's gold has it, procedures are scored against it


def field_label(field: str, gold: Dict[str, Any]) -> str:
    """Name a field is scored under (procedures_strict when the note's gold has it)."""
    return STRICT if field == "procedures" and STRICT in gold else field


def field_terms(brief: Dict[str, Any], gold: Dict[str, Any], field: str):
    """(label, predicted terms, gold terms) of one field, lowercased."""
    label = field_label(field, gold)
    keys = (STRICT,) if label == STRICT else GOLD_KEYS[field]
    vals = brief.get(field) or []
    pred = {(v["name"] if isinstance(v, dict) else v).lower() for v in vals if v}
    return label, pred, {t.lower() for k in keys for t in gold.get(k, [])}


def field_counts(brief: Dict[str, Any], gold: Dict[str, Any]) -> Dict[str, List[int]]:
    """Per field [tp, fp, fn] of the flat output against gold terms (match = one contains the other).
    Procedures use the gold `procedures_strict` list when present (key "procedures_strict")."""
    counts = {}
    for field in GOLD_KEYS:
        label, pred, goldset = field_terms(brief, gold, field)
        matched = {g for g in goldset if _matches(g, pred)}
        counts[label] = [len(matched), len({p for p in pred if not _matches(p, goldset)}),
                         len(goldset - matched)]
    return counts


def code_exists(checker: NlmOnlineSource, code: str, tries: int = 3) -> bool | None:
    """True/False if NLM answered; None if it could not be reached (not counted as invalid)."""
    for attempt in range(tries):
        data = checker._get({"terms": code, "sf": "code", "df": "code,name", "maxList": 7})
        if data is not None:
            pairs = data[3] if len(data) > 3 and isinstance(data[3], list) else []
            return any(r and r[0].upper() == code.upper().strip() for r in pairs)
        time.sleep(2 * (attempt + 1))
    return None


def _record(row: Dict[str, Any], cfg, resp) -> Dict[str, Any]:
    """One run record for the JSONL file: note, provider, model, flat output, codes,
    predicted terms and the grounding counts."""
    pred = {s.text.lower() for s in resp.symptoms if s.status == Status.PRESENT}
    pred |= {d.text.lower() for d in resp.diagnosis} | {m.name.lower() for m in resp.medications}
    return {"id": row.get("id"), "note": row["note"], "provider": host(cfg.llm_base_url), "model": cfg.model,
            "output": to_brief(resp), "icd10": [x.model_dump(mode="json") for x in resp.icd10_codes],
            "pred_terms": sorted(pred), "repair_attempts": resp.meta.repair_attempts,
            "answered_by": [a.model_dump() for a in resp.meta.answered_by],
            "unsupported_dropped": resp.meta.unsupported_dropped,
            "incoherent_dropped": resp.meta.incoherent_dropped, "dropped_facts": resp.meta.dropped_facts}


class NoteRunner:
    """Runs one note at a time on ONE provider (every call of a note goes to the same one).
    If the primary fails a note with HTTP 413/429/5xx (after its retries) and a fallback is
    configured, the whole note is re-run on the fallback; a daily-limit 429 keeps every later
    note on the fallback (sticky)."""

    def __init__(self, cfg, fallback_cfg=None):
        """``fallback_cfg`` is None when no fallback provider is used."""
        self.cfg, self.fallback_cfg, self.sticky = cfg, fallback_cfg, False

    def _try(self, row, cfg):
        """Run one note on one provider (no fallback inside the run)."""
        return _record(row, cfg, run(row["note"], cfg=cfg, fallback=False))

    def __call__(self, row: Dict[str, Any]) -> Dict[str, Any]:
        """Run one note; on a switchable failure re-run it on the fallback."""
        rid = row.get("id")
        first = self.fallback_cfg if self.sticky and self.fallback_cfg else self.cfg
        try:
            return self._try(row, first)
        except (LLMError, ExtractionFailed) as e:
            switch = (first is self.cfg and self.fallback_cfg is not None
                      and isinstance(e, LLMError) and e.status in SWITCH_ON)
            if not switch:
                stop_on_rate_limit(e, f"note {rid} ({host(first.llm_base_url)})")
                print(f"  ! note {rid} failed: {str(e)[:120]}", file=sys.stderr)
                return {"id": rid, "note": row["note"], "provider": host(first.llm_base_url),
                        "model": first.model, "error": str(e)[:300]}
            self.sticky = self.sticky or getattr(e, "daily_limit", False)
            print(f"  note {rid}: primary failed (HTTP {e.status}), re-running it on the fallback"
                  + (" (daily limit: fallback for the rest of the run)" if self.sticky else ""), file=sys.stderr)
        try:
            rec = self._try(row, self.fallback_cfg)
            return {**rec, "switched": True}
        except (LLMError, ExtractionFailed) as e:
            stop_on_rate_limit(e, f"note {rid} ({host(self.fallback_cfg.llm_base_url)})")
            print(f"  ! note {rid} failed on the fallback: {str(e)[:120]}", file=sys.stderr)
            return {"id": rid, "note": row["note"], "provider": host(self.fallback_cfg.llm_base_url),
                    "model": self.fallback_cfg.model, "error": str(e)[:300]}


def metrics(rows: List[dict], records: Dict[Any, dict], checker=None) -> Dict[str, Any]:
    """Extraction P/R/F1 per field and label-free checks over one record per row."""
    checker = checker or NlmOnlineSource()  # independent validity check of every emitted code
    valid: Dict[str, bool | None] = {}
    c = dict.fromkeys(["notes", "failed", "pred", "unsupported", "incoherent", "first_pass", "repaired",
                       "icd_emitted", "icd_invalid", "icd_unchecked"], 0)
    by_field: Dict[str, List[int]] = {}
    for row in rows:
        rec, gold = records[row.get("id")], row.get("gold", {})
        if "error" in rec:
            c["failed"] += 1
            continue
        c["notes"] += 1
        c["unsupported"] += rec["unsupported_dropped"]
        c["incoherent"] += rec["incoherent_dropped"]
        c["first_pass"] += rec["repair_attempts"] == 0
        c["repaired"] += rec["repair_attempts"] > 0
        c["pred"] += len(rec["pred_terms"])
        for code in (x["code"] for x in rec["icd10"] if x.get("code")):
            if valid.get(code.upper()) is None:  # unknown or unreachable last time: (re)check
                valid[code.upper()] = code_exists(checker, code)
            ok = valid[code.upper()]
            c["icd_unchecked" if ok is None else "icd_emitted"] += 1
            c["icd_invalid"] += ok is False
        for f, counts in field_counts(rec["output"], gold).items():
            by_field[f] = [a + b for a, b in zip(by_field.get(f, [0, 0, 0]), counts)]
    return {
        "notes": c["notes"], "failed_notes": c["failed"],
        "extraction_all_fields": prf(*[sum(v[i] for v in by_field.values()) for i in range(3)]),
        "extraction_by_field": {f: {**prf(*v), "tp": v[0], "fp": v[1], "fn": v[2]}
                                for f, v in by_field.items()},
        "unsupported_extraction_rate": round(c["unsupported"] / max(1, c["pred"]), 3),
        "incoherent_extraction_rate": round(c["incoherent"] / max(1, c["pred"]), 3),
        "schema_first_pass_validity": round(c["first_pass"] / max(1, c["notes"]), 3),
        "repair_rate": round(c["repaired"] / max(1, c["notes"]), 3),
        "icd10_invalid_code_rate": rate(c["icd_invalid"], c["icd_emitted"]),
        "icd10_codes_checked": c["icd_emitted"],
        "icd10_codes_unchecked": c["icd_unchecked"],  # NLM unreachable; not counted as invalid
    }


def score(rows: List[dict], records: Dict[Any, dict], cfg, checker=None) -> Dict[str, Any]:
    """One metrics table when one model answered every note (or the fallback serves the same
    model); per-model tables, marked "mixed", when different models answered."""
    done = [records[r.get("id")] for r in rows if "error" not in records[r.get("id")]]
    models = sorted({r.get("model") for r in done})
    fb_same = cfg.fallback_same_model and set(models) <= {cfg.model, cfg.fallback_model}
    mixed = len(models) > 1 and not fb_same
    providers = sorted({f"{r.get('provider', '?')} · {r.get('model')}" for r in done})
    head = {"prompt_version": PROMPT_ID, "model": cfg.model, "provider": host(cfg.llm_base_url),
            "answered_by": providers, "mixed": mixed, "icd10_mode": cfg.icd10_mode,
            "switched_notes": [r["id"] for r in done if r.get("switched")],
            "llm_retries": f"{cfg.llm_max_retries} (max wait {cfg.llm_retry_max_delay:g} s)",
            "extra_body_keys": sorted(cfg.llm_extra_body), "max_output_tokens": cfg.llm_max_tokens}
    if not mixed:
        m = metrics(rows, records, checker)
        return {**head, **m, "complete": m["failed_notes"] == 0}
    by_model = {mod: metrics([r for r in rows if records[r.get("id")].get("model") == mod], records, checker)
                for mod in models}
    failed = sum("error" in records[r.get("id")] for r in rows)
    return {**head, "notes": len(done), "failed_notes": failed, "complete": failed == 0, "by_model": by_model}


def load_records(path: Path) -> Dict[Any, dict]:
    """Run records from a JSONL file, keyed by note id."""
    return {r["id"]: r for r in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
                                 if l.strip())}


def quality(dataset: Path, icd10_mode: str | None, model: str | None, sleep: float,
            limit: int | None = None, only: List[str] | None = None, resume: Path | None = None,
            save: Path | None = None, budget=None, base_url: str | None = None,
            api_key_env: str | None = None, fallback: bool = True, runner=None):
    """Score the dataset. --resume reuses a previous run's per-note records and re-runs its failed
    or missing notes (or the --only ids); the report then covers every note of the dataset.
    With `save`, each note's record is appended to that file as soon as it is done, so a stopped
    run can be resumed from it. `budget(n)` is called with the number of notes to run first."""
    cfg = config(icd10_mode, model, base_url, api_key_env, fallback=fallback)
    runner = runner or NoteRunner(cfg, fallback_config(cfg))
    rows = load(dataset)[:limit]
    ids = [r.get("id") for r in rows]
    unknown = sorted(set(only or []) - set(ids))
    if unknown:
        raise SystemExit(f"--only: no note {', '.join(unknown)} in {dataset}")
    prev: Dict[Any, dict] = {}
    if resume:
        prev = load_records(resume)
        other = [i for i in ids if i in prev and prev[i]["note"] != rows[ids.index(i)]["note"]]
        allowed = {cfg.model} | ({cfg.fallback_model} if cfg.has_fallback else set())
        models = {r.get("model") for r in prev.values()} - allowed
        if other or models:
            raise SystemExit(f"--resume {resume} does not match this run: different note text {other}, "
                             f"other models {sorted(map(str, models))}")
        todo = set(only) if only else {i for i in ids if i not in prev or "error" in prev[i]}
    else:
        rows = [r for r in rows if not only or r.get("id") in only]
        todo = {r.get("id") for r in rows}
    if budget:
        budget(len(todo))
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        save.write_text("", encoding="utf-8")
    records, ran = {}, 0
    for n, row in enumerate(rows, 1):
        rid = row.get("id")
        if rid in todo:
            time.sleep(sleep if ran else 0)
            try:
                records[rid] = runner(row)
            except RateLimitStop as e:
                left = [r.get("id") for r in rows if r.get("id") not in records]
                failed = sum("error" in r for r in records.values())
                resume_hint = f" Saved in {save}; finish with --resume {save}" if save else ""
                raise RateLimitStop(f"{e} Done: {len(records)} of {len(rows)} notes ({failed} failed). "
                                    f"Left: {', '.join(map(str, left))}.{resume_hint}") from None
            ran += 1
            rec = records[rid]
            print(f"[{n}/{len(rows)}] {rid} {'failed' if 'error' in rec else 'ok'} ({rec.get('provider')})",
                  file=sys.stderr)
        else:
            records[rid] = prev[rid]
        if save:
            with save.open("a", encoding="utf-8") as f:
                f.write(json.dumps(records[rid], ensure_ascii=False) + "\n")
    report = {"dataset": rel(dataset), **score(rows, records, cfg)}
    if resume:
        report.update(resumed_from=rel(resume), rerun_notes=[i for i in ids if i in todo])
        report["complete"] = report["complete"] and report["notes"] == len(rows)
    return report, [records[r.get("id")] for r in rows]


def _field_table(by_field: Dict[str, Dict[str, Any]]) -> List[str]:
    """Markdown table rows of per-field P/R/F1 and counts."""
    md = ["| field | precision | recall | F1 | tp | fp | fn |", "|---|---|---|---|---|---|---|"]
    return md + [f"| {f} | {m['precision']} | {m['recall']} | {m['f1']} | {m['tp']} | {m['fp']} | {m['fn']} |"
                 for f, m in by_field.items()]


def write_quality(report: Dict, outputs: List[dict], command: str, ts: str | None = None) -> Path:
    """Save the quality report (JSON + Markdown) and the per-note outputs
    (runs/eval_<timestamp>.jsonl) under eval/reports; returns the .md path."""
    ts = ts or stamp()
    (REPORTS / "runs").mkdir(parents=True, exist_ok=True)
    (REPORTS / "runs" / f"eval_{ts}.jsonl").write_text(
        "\n".join(json.dumps(o, ensure_ascii=False) for o in outputs) + "\n", encoding="utf-8")
    report = {"generated": ts, "command": command, **report}
    (REPORTS / f"eval_{ts}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    header = ("prompt_version", "model", "provider", "notes", "generated", "command", "dataset", "icd10_mode")
    md = ["# Eval report", "", f"- generated: {ts}", f"- command: `{command}`",
          f"- dataset: {report['dataset']}", f"- prompt_version: {report['prompt_version']}",
          f"- primary: {report['provider']} · {report['model']}", f"- icd10_mode: {report['icd10_mode']}",
          f"- notes: {report['notes']}", f"- per-note records: eval/reports/runs/eval_{ts}.jsonl",
          "", "| metric | value |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in report.items()
           if k not in header + ("extraction_by_field", "by_model")]
    if "by_model" in report:
        for mod, m in report["by_model"].items():
            md += ["", f"## Extraction by field: {mod} ({m['notes']} notes, mixed run)", ""]
            md += _field_table(m["extraction_by_field"])
    else:
        md += ["", "## Extraction by field", ""] + _field_table(report["extraction_by_field"])
    md += ["", "## Per note", "", "| id | provider | model | result |", "|---|---|---|---|"]
    md += [f"| {o['id']} | {o.get('provider', '?')} | {o.get('model')} | "
           f"{'failed' if 'error' in o else 'ok' + (' (fallback)' if o.get('switched') else '')} |"
           for o in outputs]
    path = REPORTS / f"eval_{ts}.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


# ---- consistency ----

def _norm(v: Any) -> str:
    """Lower-case, whitespace-collapsed string, for comparing outputs."""
    return " ".join(str(v).lower().split())


def _items(output: Dict[str, Any], field: str) -> frozenset:
    """The normalised items of one list field (medications as name|dose|frequency|duration)."""
    vals = output.get(field) or []
    if field == "medications":
        return frozenset("|".join(_norm(m.get(k) or "") for k in ("name", "dose", "frequency", "duration"))
                         for m in vals)
    return frozenset(_norm(v) for v in vals)


def jaccard(a: frozenset, b: frozenset) -> float:
    """Jaccard similarity; two empty sets count as identical (1.0)."""
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def _pairwise(values: List[Any], sim) -> float:
    """Mean similarity over all pairs of values (1.0 for fewer than two)."""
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
    """Consistency summary over the notes that ran at least twice."""
    scored = [n for n in per_note if n.get("runs", 0) >= 2]
    if not scored:
        return {"notes_scored": 0}

    def mean(xs):
        """Mean rounded to 3 places."""
        return round(sum(xs) / len(xs), 3)

    return {
        "notes_scored": len(scored),
        "field_agreement": {f: mean([n["fields"][f] for n in scored]) for f in LIST_FIELDS + SCALAR_FIELDS},
        "icd10_code_set_agreement": mean([float(n["icd10_same_codes"]) for n in scored]),
        "urgency_agreement": mean([float(n["urgency_same"]) for n in scored]),
        "fully_identical_rate": mean([float(n["identical"]) for n in scored]),
    }


def consistency(n: int, k: int, model: str | None, sleep: float, dataset: Path = DATASET,
                icd10_mode: str = "rag", budget=None, base_url: str | None = None,
                api_key_env: str | None = None) -> Dict[str, Any]:
    """Run the first N notes of the dataset K times each on the primary only (no fallback)
    and measure agreement."""
    cfg = config(icd10_mode, model, base_url, api_key_env, fallback=False)
    rows = load(dataset)[:n]
    if budget:
        budget(len(rows) * k)
    per_note, failures = [], 0
    for i, row in enumerate(rows):
        outputs, errors = [], []
        for j in range(k):
            try:
                outputs.append(to_brief(run(row["note"], cfg=cfg, fallback=False)))
            except (LLMError, ExtractionFailed) as e:
                try:
                    stop_on_rate_limit(e, f"note {row.get('id', i)} run {j + 1}")
                except RateLimitStop as stop:
                    raise RateLimitStop(f"{stop} Done: {i} of {len(rows)} notes fully, {j} runs of "
                                        f"{row.get('id', i)}. Nothing is saved; re-run the command.") from None
                failures += 1
                errors.append(str(e)[:300])
                print(f"  ! {row.get('id', i)} run {j + 1} failed: {str(e)[:120]}", file=sys.stderr)
            time.sleep(sleep)
        rec = {"id": row.get("id", i), "errors": errors}
        rec.update(note_consistency(outputs) if len(outputs) >= 2 else {"runs": len(outputs)})
        rec["outputs"] = outputs
        per_note.append(rec)
        print(f"[{rec['id']}] runs ok={len(outputs)}/{k} identical={rec.get('identical')}", file=sys.stderr)
    return {"dataset": rel(dataset), "provider": host(cfg.llm_base_url), "model": cfg.model,
            "prompt_version": PROMPT_ID, "icd10_mode": cfg.icd10_mode, "n_notes": len(rows), "k_runs": k,
            "failed_runs": failures, "complete": failures == 0, "summary": aggregate(per_note),
            "per_note": per_note}


def write_consistency(result: Dict[str, Any], command: str) -> Path:
    """Save the consistency report as eval/reports/consistency_<timestamp>.json and .md; returns the .md path."""
    ts = stamp()
    result = {"generated": ts, "command": command, **result}
    (REPORTS / f"consistency_{ts}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    s = result["summary"]
    md = ["# Consistency report", "", f"- generated: {ts}", f"- command: `{command}`",
          f"- dataset: {result['dataset']} (first {result['n_notes']} notes)",
          f"- provider: {result['provider']} · model: {result['model']} · prompt: {result['prompt_version']} "
          f"· icd10_mode: {result['icd10_mode']} · fallback: off",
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


# ---- ICD-10 coding on its own (gold terms, no extraction) ----

def icd10_eval(mode: str, model: str | None, sleep: float = 0.0, dataset: Path = ICD10_GOLD,
               source=None, client=None, checker=None, budget=None, base_url: str | None = None,
               api_key_env: str | None = None, rewrite: bool | None = None,
               generic_probe: bool | None = None) -> Dict[str, Any]:
    """Code each gold term directly (primary only, no fallback) and compare with its gold code:
    correct / abstained / wrong, plus emitted codes that do not exist in ICD-10-CM (invalid).
    `rewrite` sets MEDEXTRACT_ICD10_REWRITE for the run (None: the configured value)."""
    cfg = config(mode, model, base_url, api_key_env, fallback=False)
    if rewrite is not None:
        cfg = cfg.model_copy(update={"icd10_rewrite": rewrite})
    if generic_probe is not None:
        cfg = cfg.model_copy(update={"icd10_generic_probe": generic_probe})
    rows = load(dataset)
    source = source or NlmOnlineSource()
    if mode == "rag":
        if budget:
            # one selection call per term; with rewriting at most a rewrite + a second selection
            budget(len(rows) * (3 if cfg.icd10_rewrite else 1))
        client = client or get_client(cfg, fallback=False)
    coder = Icd10Coder(source=source, cfg=cfg, client=client if mode == "rag" else None)
    checker = checker or NlmOnlineSource()
    per_term: List[Dict[str, Any]] = []
    for i, row in enumerate(rows):
        time.sleep(sleep if i and mode == "rag" else 0)
        sug = coder.resolve(row["term"], Icd10Tools(source), "CM", evidence=row["term"], status="present")
        error = next((p for p in sug.resolution_path
                      if p.startswith(("llm_error:", "rewrite:llm_error:"))), None)
        if error and "HTTP 429" in error:
            raise RateLimitStop(f"HTTP 429 at {row['id']}: stopped. Done: {i} of {len(rows)} "
                                "terms; nothing is saved, re-run the command.")
        got = sug.code
        outcome = ("abstained" if not got else
                   "correct" if got.upper() == row["gold_code"].upper() else "wrong")
        per_term.append({"id": row["id"], "term": row["term"], "gold": row["gold_code"], "code": got,
                         "description": sug.description, "outcome": outcome,
                         "exists": code_exists(checker, got) if got else None,
                         "llm_error": error, "path": sug.resolution_path,
                         "rewrite": next((p[len("rewrite:"):] for p in sug.resolution_path
                                          if p.startswith("rewrite:") and not p.startswith(
                                              ("rewrite:new_candidates", "rewrite:llm_error",
                                               "rewrite:rejected", "rewrite:unparseable"))), None)})
    count = lambda pred: sum(1 for t in per_term if pred(t))  # noqa: E731
    errors = count(lambda t: t["llm_error"])
    rag = coder.mode == "rag"
    return {"dataset": rel(dataset), "mode": coder.mode, "provider": host(cfg.llm_base_url) if rag else None,
            "model": cfg.model if rag else None, "rewrite": cfg.icd10_rewrite if rag else None,
            "generic_probe": cfg.icd10_generic_probe if rag else None,
            "probe_added": count(lambda t: any(p.startswith("generic_probe:added:") for p in t["path"])),
            "rewrites": count(lambda t: t["rewrite"] is not None),  # terms where a rewrite round ran
            "terms": len(per_term), "correct": count(lambda t: t["outcome"] == "correct"),
            "abstained": count(lambda t: t["outcome"] == "abstained"),
            "wrong": count(lambda t: t["outcome"] == "wrong"),
            "invalid": count(lambda t: t["exists"] is False),        # emitted code not in ICD-10-CM
            "unchecked": count(lambda t: t["code"] and t["exists"] is None),  # NLM unreachable
            "llm_errors": errors,  # selection calls that failed (coded by string matching instead)
            "complete": errors == 0, "per_term": per_term}


def write_icd10(result: Dict[str, Any], command: str) -> Path:
    """Save the ICD-10 report as eval/reports/icd10_<timestamp>.json and .md; returns the .md path."""
    ts = stamp()
    result = {"generated": ts, "command": command, **result}
    (REPORTS / f"icd10_{ts}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
    md = ["# ICD-10 report", "", f"- generated: {ts}", f"- command: `{command}`",
          f"- dataset: {result['dataset']}", f"- mode: {result['mode']}",
          f"- query rewriting: {'-' if result.get('rewrite') is None else ('on' if result['rewrite'] else 'off')}",
          f"- generic-code probe: {'-' if result.get('generic_probe') is None else ('on' if result['generic_probe'] else 'off')}",
          (f"- provider: {result['provider']} · model: {result['model']} · fallback: off" if result['model']
           else "- no LLM (string matching on the NLM service)"),
          "", "| metric | value |", "|---|---|"]
    md += [f"| {k} | {result[k]} |" for k in ("terms", "correct", "abstained", "wrong", "invalid",
                                              "unchecked", "llm_errors", "complete", "rewrites")
           if k in result]
    if result.get("generic_probe") is not None:
        md.append(f"| probe_added | {result.get('probe_added', 0)} |")
    md += ["", "## Per term", "",
           "| id | term | gold | code | outcome | in ICD-10-CM | rewrite phrases |", "|---|---|---|---|---|---|---|"]
    md += [f"| {t['id']} | {t['term']} | {t['gold']} | {t['code'] or '-'} | {t['outcome']} | "
           f"{'-' if t['exists'] is None else t['exists']} | {t.get('rewrite') or '-'} |"
           for t in result["per_term"]]
    path = REPORTS / f"icd10_{ts}.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


# ---- generated summaries (MACCROBAT notes, LLM summary mode) ----

SUMMARY_FIELDS = [("clinician_summary", "clinician"), ("patient_summary_en", "patient_en"),
                  ("patient_summary_ar", "patient_ar")]
DROP_REASONS = ["no_citation", "bad_citation", "uncovered_terms", "uncited_fact", "number_mismatch",
                "negation_mismatch"]
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def syllables(word: str) -> int:
    """Rough English syllable count: vowel groups, minus a silent final e; at least 1."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(n, 1)


def readability(sentences: List[str]) -> Dict[str, Any] | None:
    """Words per sentence and Flesch reading ease over a list of sentences (each list item is one
    sentence; words are alphabetic tokens, numbers are not counted). Flesch = 206.835
    - 1.015 * words/sentences - 84.6 * syllables/words. A rough formula for English only."""
    words = [w for s in sentences for w in _WORD.findall(s)]
    if not sentences or not words:
        return None
    syl = sum(syllables(w) for w in words)
    wps = len(words) / len(sentences)
    return {"sentences": len(sentences), "words": len(words), "words_per_sentence": round(wps, 1),
            "flesch": round(206.835 - 1.015 * wps - 84.6 * syl / len(words), 1)}


def summary_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pool the per-note summary records: sentences kept / dropped by reason per field, share of
    facts cited by a kept sentence (facts of the notes that got an LLM answer), readability."""
    ok = [r for r in records if "error" not in r]
    answered = [r for r in ok if not any(f.startswith(("llm_error", "unparseable"))
                                         for f in r["detail"]["fallbacks"])]
    fields: Dict[str, Any] = {}
    for field, attr in SUMMARY_FIELDS:
        kept = sum(len(r["detail"][attr]) for r in ok)
        reasons = {k: sum(1 for r in ok for d in r["detail"]["dropped"]
                          if d["field"] == field and d["reason"] == k) for k in DROP_REASONS}
        facts = sum(len(r["detail"]["facts"]) for r in answered)
        covered = sum(len({i for s in r["detail"][attr] for i in s["facts"]}) for r in answered)
        fields[field] = {"kept": kept, "dropped": sum(reasons.values()), "dropped_by_reason": reasons,
                         "notes_with_text": sum(1 for r in ok if r["detail"][attr]),
                         "facts": facts, "facts_cited": covered,
                         "facts_covered": rate(covered, facts)}
    return {"notes": len(records), "ok": len(ok), "errors": len(records) - len(ok),
            "llm_answered": len(answered),
            "template_fallback": sum(1 for r in ok if r["detail"]["mode"] == "template"),
            "fields": fields,
            "readability": {
                "patient_summary_en": readability([s["sentence"] for r in ok for s in r["detail"]["patient_en"]]),
                "clinician_summary": readability([s["sentence"] for r in ok for s in r["detail"]["clinician"]]),
            }}


def summaries_eval(dataset: Path = DATASET, limit: int | None = 10, sleep: float = 2.0,
                   model: str | None = None, base_url: str | None = None, api_key_env: str | None = None,
                   budget=None, runner=None, offset: int = 0) -> Dict[str, Any]:
    """Run extraction + the generated summaries (no ICD-10, primary only) on `limit` notes after
    skipping the first `offset`, and record each note's summary sentences, citations and dropped
    sentences."""
    cfg = config(None, model, base_url, api_key_env, fallback=False).model_copy(
        update={"summary_mode": "llm"})
    rows = load(dataset)[offset:][:limit]
    if budget:
        budget(2 * len(rows))  # extraction + summary per note (repairs add more)
    runner = runner or (lambda note: run(note, cfg=cfg, include_icd10=False, fallback=False))
    records: List[Dict[str, Any]] = []
    for i, row in enumerate(rows):
        time.sleep(sleep if i else 0)
        try:
            resp = runner(row["note"])
        except (ExtractionFailed, LLMError) as e:
            stop_on_rate_limit(e, f"note {row['id']}")
            print(f"  ! note {row['id']} failed: {str(e)[:120]}", file=sys.stderr)
            records.append({"id": row["id"], "error": str(e)[:300]})
            continue
        detail = resp.summary_detail.model_dump(mode="json")
        if any(f.startswith("llm_error") and "HTTP 429" in f for f in detail["fallbacks"]):
            raise RateLimitStop(f"HTTP 429 in the summary call at note {row['id']}: stopped. Done: {i} "
                                f"of {len(rows)} notes; nothing is saved, re-run the command.")
        records.append({"id": row["id"], "note_chars": len(row["note"]), "summary": resp.summary,
                        "patient_summary": resp.patient_summary.model_dump() if resp.patient_summary else None,
                        "detail": detail})
        print(f"  note {row['id']}: {detail['mode']}, {len(detail['facts'])} facts, "
              f"kept {len(detail['clinician'])}/{len(detail['patient_en'])}/{len(detail['patient_ar'])}, "
              f"dropped {len(detail['dropped'])}", file=sys.stderr)
    return {"dataset": rel(dataset), "provider": host(cfg.llm_base_url), "model": cfg.model,
            "offset": offset, "limit": limit, "metrics": summary_metrics(records), "per_note": records}



# ---- re-check stored summary sentences with the current checks (offline) ----

def recheck_summaries(report: Path) -> Dict[str, Any]:
    """Apply the CURRENT sentence checks to the dropped sentences stored in a
    summaries report (no LLM). Evidence spans are not stored in reports, so the
    clinician word check only sees fact texts: stricter than a live run, so the
    number kept is a lower bound. Sentences kept at the time are not re-judged."""
    from medextract.reporting.summary import check_sentences
    from medextract.schemas import SummaryFact
    data = json.loads(report.read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = []
    for note in data["per_note"]:
        det = note.get("detail") or {}
        facts = [SummaryFact(**f) for f in det.get("facts", [])]
        support = {f.id: f.text for f in facts}
        for d in det.get("dropped", []):
            kept, dropped = check_sentences([{"sentence": d["sentence"], "facts": d["facts"]}],
                                            d["field"], facts, support, {})
            rows.append({"id": note["id"], "field": d["field"], "sentence": d["sentence"],
                         "old_reason": d["reason"],
                         "now": "kept" if kept else dropped[0].reason if dropped else "dropped"})
    by_field: Dict[str, Dict[str, int]] = {}
    for r in rows:
        f = by_field.setdefault(r["field"], {"dropped_then": 0, "kept_now": 0})
        f["dropped_then"] += 1
        f["kept_now"] += r["now"] == "kept"
    return {"source_report": rel(report), "by_field": by_field, "sentences": rows}


def write_recheck(result: Dict[str, Any], command: str) -> Path:
    """Save the summary re-check report as eval/reports/recheck_<timestamp>.json and .md; returns the .md path."""
    ts = stamp()
    md = ["# Summary re-check report (offline, no LLM)", "", f"- generated: {ts}",
          f"- command: `{command}`", f"- source report: {result['source_report']}",
          "- current checks applied to the sentences that run dropped; evidence spans are not "
          "stored, so the clinician word check sees fact texts only (lower bound)", "",
          "| field | dropped then | kept now |", "|---|---|---|"]
    md += [f"| {k} | {v['dropped_then']} | {v['kept_now']} |" for k, v in result["by_field"].items()]
    md += ["", "| note | field | then | now | sentence |", "|---|---|---|---|---|"]
    md += [f"| {r['id']} | {r['field']} | {r['old_reason']} | {r['now']} | {r['sentence']} |"
           for r in result["sentences"]]
    (REPORTS / f"recheck_{ts}.json").write_text(
        json.dumps({"generated": ts, "command": command, **result}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    path = REPORTS / f"recheck_{ts}.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path

def write_summaries(result: Dict[str, Any], command: str) -> Path:
    """Save the summaries report as eval/reports/summaries_<timestamp>.json and .md; returns the .md path."""
    ts = stamp()
    result = {"generated": ts, "command": command, **result}
    (REPORTS / f"summaries_{ts}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                                  encoding="utf-8")
    m = result["metrics"]
    md = ["# Generated summaries report", "", f"- generated: {ts}", f"- command: `{command}`",
          f"- dataset: {result['dataset']} (notes {result.get('offset', 0) + 1}-"
          f"{result.get('offset', 0) + m['notes']}, ids {result['per_note'][0]['id'] if result['per_note'] else '-'}"
          f"-{result['per_note'][-1]['id'] if result['per_note'] else '-'})",
          f"- provider: {result['provider']} · model: {result['model']} · fallback: off · ICD-10: off",
          f"- notes: {m['notes']} · ok: {m['ok']} · errors: {m['errors']} · "
          f"LLM answered: {m['llm_answered']} · whole summary fell back to the template: {m['template_fallback']}",
          "", "## Sentences kept and dropped", "",
          "| field | kept | dropped | " + " | ".join(DROP_REASONS) + " | notes with text |",
          "|---|---|---|" + "---|" * len(DROP_REASONS) + "---|"]
    for field, f in m["fields"].items():
        md.append(f"| {field} | {f['kept']} | {f['dropped']} | "
                  + " | ".join(str(f["dropped_by_reason"][k]) for k in DROP_REASONS)
                  + f" | {f['notes_with_text']} of {m['ok']} |")
    md += ["", "## Facts covered", "",
           "Share of the numbered facts cited by at least one kept sentence (notes the LLM answered).", "",
           "| field | facts | cited | covered |", "|---|---|---|---|"]
    pct = lambda x: "-" if x is None else f"{x:.1%}"  # noqa: E731
    md += [f"| {field} | {f['facts']} | {f['facts_cited']} | {pct(f['facts_covered'])} |"
           for field, f in m["fields"].items()]
    md += ["", "## Readability (kept English sentences, computed locally)", "",
           "Flesch reading ease: higher is easier (60-70 plain English, below 30 very difficult). "
           "Syllables are counted with a rough vowel-group rule.", "",
           "| summary | sentences | words | words per sentence | Flesch reading ease |", "|---|---|---|---|---|"]
    for name, r in m["readability"].items():
        md.append(f"| {name} | " + (" | ".join(str(r[k]) for k in ("sentences", "words", "words_per_sentence",
                                                                     "flesch")) if r else "- | - | - | -") + " |")
    md += ["", "## Per note", "",
           "| id | note chars | facts | mode | kept clinician / EN / AR | dropped | fallbacks |",
           "|---|---|---|---|---|---|---|"]
    for r in result["per_note"]:
        if "error" in r:
            md.append(f"| {r['id']} | - | - | failed | - | - | {r['error'][:80]} |")
            continue
        d = r["detail"]
        md.append(f"| {r['id']} | {r['note_chars']} | {len(d['facts'])} | {d['mode']} | "
                  f"{len(d['clinician'])} / {len(d['patient_en'])} / {len(d['patient_ar'])} | "
                  f"{len(d['dropped'])} | {'; '.join(d['fallbacks']) or '-'} |")
    path = REPORTS / f"summaries_{ts}.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


# ---- grounding test set (real MACCROBAT notes, no LLM) ----

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_STOP = {"with", "from", "that", "this", "were", "which", "after", "into", "their", "there", "than",
         "have", "been", "also", "and", "the", "for", "was", "his", "her", "who", "had", "of", "in",
         "on", "at", "to", "a", "an", "or", "by", "as", "is", "be", "no", "not"}


def sentences(note: str) -> List[str]:
    """Split a note into sentences (non-empty, stripped)."""
    return [s.strip() for s in _SENT.split(note) if s.strip()]


def content_words(text: str) -> set:
    """Lower-case words of 3+ characters that are not stop words."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in _STOP}


def _contains(text: str, term: str) -> bool:
    """True if ``term`` occurs in ``text`` as whole words (case-insensitive)."""
    return re.search(r"(?<![a-z0-9])" + re.escape(term.lower()) + r"(?![a-z0-9])", text.lower()) is not None


def build_grounding_set(rows: List[dict], n_notes: int = 10, seed: int = 42) -> List[dict]:
    """10 notes x 4 cases from real MACCROBAT notes (deterministic for a seed):
      keep  1: a gold diagnosis of the note, cited to the real sentence that contains it
      keep  2: a gold symptom of the note, cited to the real sentence that contains it
      reject 1: a gold diagnosis of a DIFFERENT note (none of its words occur in this note),
                cited to a real sentence of this note
      reject 2: a gold fact of this note cited to a real sentence of this note that shares
                no word with it"""
    rng = random.Random(seed)

    def located(row, key):
        """Gold terms of ``key`` (5+ characters) with the first note sentence containing each."""
        out = []
        for t in row["gold"].get(key, []):
            if len(t) >= 5 and len(content_words(t)) >= 1:
                sent = next((s for s in sentences(row["note"]) if _contains(s, t)), None)
                if sent:
                    out.append((t, sent))
        return out

    usable = [r for r in rows if len(located(r, "diagnosis")) >= 2 and located(r, "symptoms_present")]
    picked = sorted(rng.sample(usable, n_notes), key=lambda r: r["id"])
    cases = []
    for row in picked:
        sents = sentences(row["note"])
        note_words = content_words(row["note"])
        diag, symp = located(row, "diagnosis"), located(row, "symptoms_present")
        d_keep, s_keep = rng.choice(diag), rng.choice(symp)
        foreign = sorted({t for r in rows if r["id"] != row["id"] for t in r["gold"].get("diagnosis", [])
                          if len(t) >= 5 and content_words(t) and not content_words(t) & note_words})
        f_term = rng.choice(foreign)
        f_sent = rng.choice([s for s in sents if len(s) >= 40])
        other = [(t, s) for t, s in diag if t != d_keep[0]]
        o_term = rng.choice(other)[0]
        o_sent = rng.choice([s for s in sents if len(s) >= 40 and not content_words(s) & content_words(o_term)])

        def case(k, kind, field, text, evidence, expected):
            """One grounding test case: a single injected fact and the expected verdict."""
            return {"id": f"{row['id']}-{k}", "note_id": row["id"], "kind": kind, "expected": expected,
                    "note": row["note"],
                    "injected": {field: [{"text": text, "status": "present", "evidence": evidence}]}}
        cases += [case(1, "gold diagnosis, real span", "diagnosis", d_keep[0], d_keep[1], "keep"),
                  case(2, "gold symptom, real span", "symptoms", s_keep[0], s_keep[1], "keep"),
                  case(3, "diagnosis from another note, unrelated sentence", "diagnosis", f_term, f_sent, "reject"),
                  case(4, "gold diagnosis, sentence that does not mention it", "diagnosis", o_term, o_sent,
                       "reject")]
    return cases


def build_grounding(out: Path = GROUNDING_SET, dataset: Path = DATASET, seed: int = 42) -> Path:
    """Build the grounding test set from 10 MACCROBAT notes and save it to ``out``."""
    cases = build_grounding_set(load(dataset), seed=seed)
    meta = {"_meta": {
        "source": f"10 real MACCROBAT2020 case reports from {rel(dataset)} (CC BY 4.0, "
                  "DOI 10.6084/m9.figshare.9764942.v2), picked with random.Random(%d)" % seed,
        "construction": build_grounding_set.__doc__.split("\n", 1)[1].strip(),
        "use": "python -m eval.evaluate grounding feeds each injected output to the grounding step "
               "(no LLM); a keep case must survive, a reject case must be dropped"}}
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [meta] + cases) + "\n", encoding="utf-8")
    return out


def grounding_report(dataset: Path = GROUNDING_SET) -> Dict:
    """Feed crafted model outputs to ground(): unsupported facts must go, supported ones stay."""
    cfg = get_settings()
    reject = kept_reject = keep = kept_keep = 0
    failures: List[str] = []
    by_kind: Dict[str, List[int]] = {}
    for row in load(dataset):
        res = ground(row["note"], LLMExtraction.model_validate(row["injected"]),
                     cfg.fuzzy_grounding_threshold, min_coverage=cfg.coherence_min_coverage,
                     token_fuzz=cfg.coherence_token_fuzz).result
        survived = bool(res.chief_complaint) or any(
            (res.symptoms, res.diagnosis, res.medical_history, res.procedures, res.medications))
        ok = survived if row["expected"] == "keep" else not survived
        kind = by_kind.setdefault(row.get("kind", row["expected"]), [0, 0])
        kind[0], kind[1] = kind[0] + ok, kind[1] + 1
        if row["expected"] == "reject":
            reject, kept_reject = reject + 1, kept_reject + survived
            failures += [f"{row['id']}: FALSE ACCEPT (unsupported fact kept)"] if survived else []
        else:
            keep, kept_keep = keep + 1, kept_keep + survived
            failures += [] if survived else [f"{row['id']}: FALSE REJECT (supported fact dropped)"]
    return {"dataset": rel(dataset), "cases": reject + keep,
            "rejection_rate": round((reject - kept_reject) / max(1, reject), 3),
            "retention_rate": round(kept_keep / max(1, keep), 3),
            "false_accept": kept_reject, "false_reject": keep - kept_keep,
            "by_kind": {k: f"{v[0]}/{v[1]} correct" for k, v in by_kind.items()}, "failures": failures}


def write_grounding(result: Dict[str, Any], command: str) -> Path:
    """Save the grounding report as eval/reports/grounding_<timestamp>.json and .md; returns the .md path."""
    ts = stamp()
    result = {"generated": ts, "command": command, **result}
    (REPORTS / f"grounding_{ts}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    md = ["# Grounding report", "", f"- generated: {ts}", f"- command: `{command}`",
          f"- dataset: {result['dataset']} (no LLM)", "", "| metric | value |", "|---|---|"]
    md += [f"| {k} | {result[k]} |" for k in ("cases", "rejection_rate", "retention_rate",
                                              "false_accept", "false_reject")]
    md += ["", "| case kind | result |", "|---|---|"] + [f"| {k} | {v} |" for k, v in result["by_kind"].items()]
    md += ["", "Failures: " + ("; ".join(result["failures"]) or "none")]
    path = REPORTS / f"grounding_{ts}.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


# ---- error analysis (offline, per-note records of a quality run) ----

ERROR_CATEGORIES = ["abbreviation", "span size", "mentioned but not about the patient",
                    "dropped by grounding", "gold-label noise", "genuinely missed", "other"]
_NOT_PATIENT = re.compile(r"\b(no|not|without|denied|denies|negative|ruled out|rule out|excluded|unlikely|"
                          r"family|mother|father|sister|brother|son|daughter|risk of|differential)\b", re.I)
_VAGUE = {"disease", "diseases", "lesion", "lesions", "mass", "masses", "failure", "infection", "injury",
          "condition", "abnormality", "abnormalities", "complication", "complications", "malignancy",
          "tumor", "tumour", "findings", "process", "involvement", "symptoms", "history", "pathology"}
_FUNCTION_END = re.compile(r"\b(of|in|on|with|to|and|or|the|a|an)$")


def _initials(term: str) -> str:
    """First letters of the term's words, skipping short function words (for abbreviations)."""
    return "".join(w[0] for w in re.findall(r"[a-z0-9]+", term) if w not in {"of", "and", "the", "in", "to"})


def _is_abbrev(term: str, others: set, note: str) -> bool:
    """A short single token written in capitals in the note, or the initials of a term on the
    other side (or the other way round)."""
    if " " not in term and len(term) <= 6 and re.search(r"\b" + re.escape(term.upper()) + r"\b", note):
        return True
    return any((" " not in o and len(o) <= 6 and _initials(term) == o) or
               (" " not in term and len(term) <= 6 and _initials(o) == term) for o in others)


def classify(term: str, kind: str, others: set, note: str, dropped: List[str]) -> str:
    """Rule-based category of one error (kind "missed" = gold term not extracted, "extra" =
    extracted term not in gold). The first rule that applies wins."""
    if _is_abbrev(term, others, note):
        return "abbreviation"
    if any(content_words(term) & content_words(o) for o in others):
        return "span size"
    if kind == "missed":
        if any(_matches(term, {d}) for d in dropped):
            return "dropped by grounding"
        if any(_NOT_PATIENT.search(s) for s in sentences(note) if _contains(s, term)):
            return "mentioned but not about the patient"
        if term in _VAGUE or _FUNCTION_END.search(term) or re.search(r"\d", term):
            return "gold-label noise"
        if _contains(note, term):
            return "genuinely missed"
    return "other"


def _dropped_texts(rec: Dict[str, Any]) -> List[str]:
    """Lower-cased texts of the facts grounding dropped in one run record."""
    out = []
    for d in rec.get("dropped_facts") or []:
        text = d.split(":", 1)[-1]
        out.append(re.sub(r"\((evidence_not_found|incoherent)\)$", "", text).strip().lower())
    return out


def error_analysis(run_file: Path, dataset: Path = DATASET) -> Dict[str, Any]:
    """Sort every missed and extra term of a quality run into an error category
    (abbreviation, span size, not about the patient, dropped by grounding, ...)."""
    gold = {r["id"]: r["gold"] for r in load(dataset)}
    records = list(load_records(run_file).values())
    counts = {kind: {} for kind in ("missed", "extra")}
    examples: Dict[str, List[Dict[str, str]]] = {c: [] for c in ERROR_CATEGORIES}
    has_dropped = any("dropped_facts" in r for r in records)
    for rec in records:
        if "error" in rec:
            continue
        g, note, dropped = gold[rec["id"]], rec["note"], _dropped_texts(rec)
        for field in GOLD_KEYS:
            label, pred, goldset = field_terms(rec["output"], g, field)
            errs = [(t, "missed", pred) for t in sorted(goldset) if not _matches(t, pred)]
            errs += [(t, "extra", goldset) for t in sorted(pred) if not _matches(t, goldset)]
            for term, kind, others in errs:
                cat = classify(term, kind, others, note, dropped)
                per = counts[kind].setdefault(label, dict.fromkeys(ERROR_CATEGORIES, 0))
                per[cat] += 1
                if len(examples[cat]) < 2 and not any(e["field"] == label for e in examples[cat]):
                    sent = next((s for s in sentences(note) if _contains(s, term)), "")
                    examples[cat].append({"note": rec["id"], "field": label, "kind": kind, "term": term,
                                          "context": (sent[:160] + "…") if len(sent) > 160 else sent})
    report = run_file.parent.parent / (run_file.stem + ".md")  # runs/eval_X.jsonl -> eval_X.md
    m = re.search(r"^- provider: (\S+)", report.read_text(encoding="utf-8"), re.M) if report.exists() else None
    fallback_host = m.group(1) if m else "?"  # older records keep the provider only in the report
    models = sorted({f"{r.get('provider', fallback_host)} · {r.get('model')}" for r in records if "error" not in r})
    return {"run": rel(run_file), "dataset": rel(dataset), "answered_by": models,
            "notes": sum("error" not in r for r in records), "counts": counts, "examples": examples,
            "dropped_facts_recorded": has_dropped}


def write_errors(result: Dict[str, Any], command: str) -> Path:
    """Save the error-analysis report as eval/reports/errors_<timestamp>.json and .md; returns the .md path."""
    ts = stamp()
    result = {"generated": ts, "command": command, **result}
    (REPORTS / f"errors_{ts}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    md = ["# Error analysis", "", f"- generated: {ts}", f"- command: `{command}`",
          f"- run: {result['run']} ({result['notes']} notes; {', '.join(result['answered_by'])})",
          f"- dataset: {result['dataset']}",
          "- rules, first match wins: abbreviation (short capitalised token, or initials of a term on the "
          "other side); span size (shares a content word with a term on the other side); dropped by "
          "grounding (missed gold term matches a fact the grounding step removed); mentioned but not "
          "about the patient (its sentence has a negation, family or differential cue); gold-label "
          "noise (vague single word, digits, or ends in a function word); genuinely missed (the gold "
          "term occurs verbatim in the note); other."]
    if not result["dropped_facts_recorded"]:
        md.append("- this run did not record the facts removed by grounding, so \"dropped by grounding\" "
                  "cannot be attributed (count 0); those errors fall in the later categories.")
    for kind, title in (("missed", "Missed gold terms (false negatives)"), ("extra", "Extra extracted terms (false positives)")):
        fields = list(result["counts"][kind])
        md += ["", f"## {title}", "", "| category | " + " | ".join(fields) + " | total |",
               "|---|" + "---|" * (len(fields) + 1)]
        for cat in ERROR_CATEGORIES:
            vals = [result["counts"][kind][f][cat] for f in fields]
            if sum(vals):
                md.append(f"| {cat} | " + " | ".join(map(str, vals)) + f" | {sum(vals)} |")
        tot = [sum(result["counts"][kind][f].values()) for f in fields]
        md.append("| **total** | " + " | ".join(map(str, tot)) + f" | {sum(tot)} |")
    md += ["", "## Examples (2 per category)", "", "| category | note | field | missed/extra | term | sentence in the note |",
           "|---|---|---|---|---|---|"]
    for cat, exs in result["examples"].items():
        md += [f"| {cat} | {e['note']} | {e['field']} | {e['kind']} | {e['term']} | "
               f"{e['context'].replace('|', '/') or '(not found verbatim)'} |" for e in exs]
    path = REPORTS / f"errors_{ts}.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


# ---- MACCROBAT (expert-annotated case reports) ----

MACCROBAT_URL = ("https://huggingface.co/datasets/singh-aditya/MACCROBAT_biomedical_ner/resolve/"
                 "1470ebf27c9fdf65850ceb841ccd757e4aa79aa5/MACCROBAT2020-V2.json")
MACCROBAT_OUT = ROOT / "datasets" / "maccrobat_30.jsonl"
# MACCROBAT entity label -> gold key. Other labels are ignored.
# The data has no medication-dosage links, so medications are names only.
MACCROBAT_LABELS = {"SIGN_SYMPTOM": "symptoms_present", "DISEASE_DISORDER": "diagnosis",
                    "HISTORY": "medical_history", "MEDICATION": "medications",
                    "DIAGNOSTIC_PROCEDURE": "procedures", "THERAPEUTIC_PROCEDURE": "procedures"}


def _word_pattern(words, plural: bool = True) -> "re.Pattern[str]":
    """Whole-word regex for `words`; with plural, also "-s"/"-es" (and "-y" -> "-ies")."""
    def alt(w):
        """Regex for one word, with plural endings if requested."""
        if not plural:
            return re.escape(w)
        return re.escape(w[:-1]) + "(?:y|ies)" if w.endswith("y") else re.escape(w) + "(?:s|es)?"
    return re.compile(r"\b(?:" + "|".join(alt(w) for w in words) + r")\b")


# Gold-label cleaning, applied in this order by build-maccrobat (counts go to _meta.cleaning).
BRACKETS = re.compile(r"[()\[\]{}®™]")
MIN_TERM_LEN = 3
NEGATION_CUES = ("no", "not", "without", "denied", "negative for", "did not", "ruled out")
MEASUREMENT_WORDS = ("pressure", "rate", "temperature", "saturation", "level", "value", "count",
                     "function", "status", "situation", "index")
LAB_TESTS = ("hemoglobin", "haemoglobin", "glucose", "creatinine", "urea", "bilirubin", "sodium",
             "potassium", "chloride", "calcium", "magnesium", "phosphate", "phosphorus", "albumin",
             "protein", "platelet", "leukocyte", "blood cell", "wbc", "rbc", "cbc", "hba1c", "troponin",
             "bnp", "natriuretic peptide", "d-dimer", "fibrinogen", "ferritin", "iron", "cortisol",
             "prolactin", "tsh", "thyroxine", "triiodothyronine", "ft3", "ft4", "inr", "prothrombin",
             "crp", "aminotransferase", "alp", "ldh", "lactate dehydrogenase", "bun", "hco3", "pao2",
             "pco2", "sao2", "spo2", "antibody", "antigen", "igg", "iga", "igm", "marker", "enzyme",
             "electrolyte", "catecholamine", "metanephrine", "normetanephrine", "epinephrine",
             "norepinephrine", "hormone", "complement", "antithrombin", "cytokeratin", "keratin",
             "vitamin", "egfr", "urinalysis", "culture", "pcr")
PROCEDURE_WORDS = ("scan", "ct", "mri", "x-ray", "ultrasound", "echocardiography", "ecg", "ekg",
                   "biopsy", "endoscopy", "colonoscopy", "angiography", "catheterization", "surgery",
                   "resection", "transplant", "dialysis", "intubation", "ventilation", "excision",
                   "puncture", "drainage", "implantation")
_NEGATION = _word_pattern(NEGATION_CUES, plural=False)
_MEASUREMENT = _word_pattern(MEASUREMENT_WORDS)
_LAB = _word_pattern(LAB_TESTS)
_PROCEDURE = _word_pattern(PROCEDURE_WORDS)
CLEANING_RULES = {
    "brackets": "strip ( ) [ ] { } ® ™ from each term; drop terms that become empty or a duplicate",
    "short": f"drop terms shorter than {MIN_TERM_LEN} characters",
    "negation": "drop terms containing a negation cue (whole words): " + ", ".join(NEGATION_CUES),
    "measurement": ("procedures only: drop terms containing a measurement word (" + ", ".join(MEASUREMENT_WORDS)
                    + "; plurals included) or a lab-test name (" + ", ".join(LAB_TESTS)
                    + ") with no procedure word"),
    STRICT: ("procedures_strict = the cleaned diagnostic + therapeutic procedure terms that contain a "
             "procedure word (" + ", ".join(PROCEDURE_WORDS) + "; whole words, plurals included); "
             "the procedures field is scored against it"),
}


def _drop_reason(term: str, key: str) -> str | None:
    """The cleaning rule (after bracket stripping) that removes `term` from gold `key`, else None."""
    if len(term) < MIN_TERM_LEN:
        return "short"
    if _NEGATION.search(term):
        return "negation"
    if key == "procedures" and (_MEASUREMENT.search(term)
                                or (_LAB.search(term) and not _PROCEDURE.search(term))):
        return "measurement"
    return None


def maccrobat_gold(entities: List[Dict[str, Any]],
                   removed: Dict[str, Dict[str, int]] | None = None) -> Dict[str, List[str]]:
    """Map MACCROBAT entities ({"text", "label", ...}) to cleaned gold terms (lowercase, deduplicated)
    plus `procedures_strict`. Each dropped term is counted in removed[rule][gold key]."""
    removed = {} if removed is None else removed
    gold: Dict[str, List[str]] = {}
    seen: set = set()
    for e in entities:
        key = MACCROBAT_LABELS.get(str(e.get("label", "")).upper())
        raw = " ".join(str(e.get("text", "")).lower().split())
        if not key or not raw or (key, raw) in seen:
            continue
        seen.add((key, raw))
        term = " ".join(BRACKETS.sub("", raw).split())
        bucket = gold.setdefault(key, [])
        reason = "brackets" if not term or term in bucket else _drop_reason(term, key)
        if reason:
            removed.setdefault(reason, {}).setdefault(key, 0)
            removed[reason][key] += 1
        else:
            bucket.append(term)
    gold = {k: v for k, v in gold.items() if v}
    gold[STRICT] = [t for t in gold.get("procedures", []) if _PROCEDURE.search(t)]
    return gold


def build_maccrobat(n: int = 30, seed: int = 42, out: Path = MACCROBAT_OUT) -> Path:
    """Download MACCROBAT2020 (HuggingFace mirror, pinned revision), sample N reports, write
    cleaned gold JSONL and print how many gold terms each cleaning rule removed per field."""
    import httpx

    data = httpx.get(MACCROBAT_URL, timeout=120, follow_redirects=True).raise_for_status().json()["data"]
    picked = sorted(random.Random(seed).sample(range(len(data)), n))
    removed: Dict[str, Dict[str, int]] = {}
    rows = [{"id": f"MAC{i:03d}", "note": data[i]["full_text"],
             "gold": maccrobat_gold(data[i]["ner_info"], removed)} for i in picked]
    removed = {r: removed.get(r, {}) for r in ("brackets", "short", "negation", "measurement")}
    meta = {"_meta": {
        "source": "MACCROBAT2020 (Caufield et al.), clinical case reports annotated by clinical experts",
        "doi": "10.6084/m9.figshare.9764942.v2", "dataset_url": "https://doi.org/10.6084/m9.figshare.9764942.v2",
        "paper_url": "https://www.medrxiv.org/content/10.1101/19009118v1",
        "licence": "CC BY 4.0", "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        "mirror": MACCROBAT_URL, "sample": f"{n} of {len(data)} reports, random.Random({seed}).sample",
        "labels": MACCROBAT_LABELS,
        "cleaning": {"rules": CLEANING_RULES, "removed": removed}}}
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [meta] + rows) + "\n",
                   encoding="utf-8")
    kept = {k: sum(len(r["gold"].get(k, [])) for r in rows)
            for k in sorted({k for r in rows for k in r["gold"]})}
    print("gold terms removed per rule and field:")
    for rule, per_field in removed.items():
        print(f"  {rule}: {per_field or 0}")
    print(f"gold terms kept: {kept}")
    return out


# ---- test cases ----

def testcases(ids: List[str], sleep: float, budget=None) -> None:
    """Re-run saved test cases through the live pipeline (fallback provider allowed) and overwrite
    their outputs; each saved output's meta.answered_by names the provider and model."""
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    ids = ids or list(cases)
    missing = [i for i in ids if i not in cases]
    if missing:
        raise SystemExit(f"no test case {', '.join(missing)} in {CASES_FILE}")
    cfg = config(fallback=True)  # model, ICD-10 mode and providers from .env
    if budget:
        budget(len(ids))  # at least one extraction call per case, plus ICD-10 selection calls
    for i, case_id in enumerate(ids):
        time.sleep(sleep if i else 0)
        note = cases[case_id]["input"]
        try:
            resp = run(note, cfg=cfg, fallback=True)
        except LLMError as e:
            stop_on_rate_limit(e, case_id)
            raise
        data = resp.model_dump(mode="json")
        data["flat"] = to_brief(resp)
        cases[case_id] = {"input": note, "output": data}
        CASES_FILE.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        who = ", ".join(f"{a.provider} · {a.model} ({a.calls} calls)" for a in resp.meta.answered_by)
        fallback = [c["source_term"] for c in data["icd10_codes"] if "fallback:deterministic" in c["resolution_path"]]
        print(f"{case_id}: updated, answered by {who or 'no LLM call'}"
              + (f" (ICD-10 string-matching fallback: {fallback})" if fallback else ""))


def _provider_args(p: argparse.ArgumentParser, fallback_choice: bool = True) -> None:
    """Add the shared --model/--base-url/--api-key-env (and --no-fallback) options."""
    p.add_argument("--model")
    p.add_argument("--base-url", help="provider base URL instead of MEDEXTRACT_LLM_BASE_URL")
    p.add_argument("--api-key-env", help="NAME of the environment variable (or .env entry) holding its key")
    if fallback_choice:
        p.add_argument("--no-fallback", action="store_true", help="never use the fallback provider")
    else:
        p.add_argument("--no-fallback", action="store_true", help="accepted; this command never uses it")


def main() -> None:
    """Command line: one sub-command per evaluation (see the module docstring)."""
    ap = argparse.ArgumentParser(prog="python -m eval.evaluate", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("quality", help="per-field P/R/F1 on MACCROBAT")
    q.add_argument("--dataset", default=str(DATASET))
    q.add_argument("--icd10-mode", choices=["rag", "deterministic"])
    _provider_args(q)
    q.add_argument("--sleep", type=float, default=0.0)
    q.add_argument("--limit", type=int, help="score only the first N notes")
    q.add_argument("--only", help="comma-separated note ids to run (with --resume: re-run these)")
    q.add_argument("--resume", help="per-note records (eval/reports/runs/eval_<ts>.jsonl) of an earlier "
                                    "run: re-run only its failed notes and write one merged report")
    c = sub.add_parser("consistency", help="agreement over repeated runs (no fallback)")
    c.add_argument("--dataset", default=str(DATASET))
    c.add_argument("--n", type=int, default=10, help="number of notes (first N)")
    c.add_argument("--k", type=int, default=5, help="runs per note")
    c.add_argument("--icd10-mode", choices=["rag", "deterministic"], default="rag")
    _provider_args(c, fallback_choice=False)
    c.add_argument("--sleep", type=float, default=2.0)
    i10 = sub.add_parser("icd10", help="code the gold ICD-10 terms directly (no extraction, no fallback)")
    i10.add_argument("--mode", choices=["rag", "deterministic"], required=True)
    i10.add_argument("--rewrite", choices=["on", "off"],
                     help="RAG query rewriting for this run (default: MEDEXTRACT_ICD10_REWRITE)")
    i10.add_argument("--generic-probe", choices=["on", "off"],
                     help="RAG generic-code probe for this run (default: MEDEXTRACT_ICD10_GENERIC_PROBE)")
    _provider_args(i10, fallback_choice=False)
    i10.add_argument("--sleep", type=float, default=0.0)
    sm = sub.add_parser("summaries", help="generated summaries: kept/dropped sentences, facts covered, "
                                          "readability (no ICD-10, no fallback)")
    sm.add_argument("--dataset", default=str(DATASET))
    sm.add_argument("--offset", type=int, default=0, help="skip the first K notes")
    sm.add_argument("--limit", type=int, default=10, help="then take N notes")
    _provider_args(sm, fallback_choice=False)
    sm.add_argument("--sleep", type=float, default=2.0)
    sub.add_parser("grounding", help="grounding test set from MACCROBAT notes (offline)")
    rc = sub.add_parser("recheck-summaries", help="current sentence checks on a stored summaries "
                                                  "report's dropped sentences (offline)")
    rc.add_argument("--report", required=True, help="eval/reports/summaries_<ts>.json")
    e = sub.add_parser("errors", help="error categories of a quality run (offline)")
    e.add_argument("--run", required=True, help="per-note records, eval/reports/runs/eval_<ts>.jsonl")
    e.add_argument("--dataset", default=str(DATASET))
    t = sub.add_parser("testcases", help="regenerate examples/test_cases.json")
    t.add_argument("cases", nargs="*", help="case ids (default: all)")
    t.add_argument("--sleep", type=float, default=30.0)
    sub.add_parser("build-maccrobat", help="download MACCROBAT and write eval/datasets/maccrobat_30.jsonl")
    sub.add_parser("build-grounding", help="write eval/datasets/grounding_maccrobat.jsonl")
    args = ap.parse_args()
    command = "python -m eval.evaluate " + " ".join(sys.argv[1:])
    REPORTS.mkdir(parents=True, exist_ok=True)

    if args.cmd == "quality":
        only = [i.strip() for i in args.only.split(",") if i.strip()] if args.only else None
        ts = stamp()
        save = REPORTS / "runs" / f"eval_{ts}.jsonl"
        print(f"per-note records: {save} (resume with --resume {save})", file=sys.stderr)
        cfg = config(args.icd10_mode, args.model, args.base_url, args.api_key_env, not args.no_fallback)
        fb = fallback_config(cfg)
        print(f"primary: {provider_line(cfg)}" + (f"; fallback between notes: {provider_line(fb)}" if fb else
                                                  "; no fallback"), file=sys.stderr)
        report, outputs = quality(Path(args.dataset), args.icd10_mode, args.model, args.sleep, args.limit,
                                  only, Path(args.resume) if args.resume else None, save,
                                  budget=lambda n: require_budget(cfg, n, f"quality ({n} notes)"),
                                  base_url=args.base_url, api_key_env=args.api_key_env,
                                  fallback=not args.no_fallback)
        print(json.dumps(report, indent=2))
        print(f"report written to {write_quality(report, outputs, command, ts)}")
    elif args.cmd == "consistency":
        cfg = config(args.icd10_mode, args.model, args.base_url, args.api_key_env)
        print(f"provider: {provider_line(cfg)}; no fallback", file=sys.stderr)
        result = consistency(args.n, args.k, args.model, args.sleep, Path(args.dataset), args.icd10_mode,
                             budget=lambda n: require_budget(cfg, n, f"consistency ({n} runs)"),
                             base_url=args.base_url, api_key_env=args.api_key_env)
        print(json.dumps(result["summary"], indent=2))
        print(f"report written to {write_consistency(result, command)}")
    elif args.cmd == "icd10":
        cfg = config(args.mode, args.model, args.base_url, args.api_key_env)
        result = icd10_eval(args.mode, args.model, args.sleep,
                            budget=lambda n: require_budget(cfg, n, f"icd10 rag ({n} calls)"),
                            base_url=args.base_url, api_key_env=args.api_key_env,
                            rewrite=None if args.rewrite is None else args.rewrite == "on",
                            generic_probe=None if args.generic_probe is None
                            else args.generic_probe == "on")
        print(json.dumps({k: v for k, v in result.items() if k != "per_term"}, indent=2))
        print(f"report written to {write_icd10(result, command)}")
    elif args.cmd == "summaries":
        cfg = config(None, args.model, args.base_url, args.api_key_env)
        print(f"provider: {provider_line(cfg)}; no fallback", file=sys.stderr)
        result = summaries_eval(Path(args.dataset), args.limit, args.sleep, args.model, args.base_url,
                                args.api_key_env,
                                budget=lambda n: require_budget(cfg, n, f"summaries ({n} calls)"),
                                offset=args.offset)
        print(json.dumps(result["metrics"], indent=2, ensure_ascii=False))
        print(f"report written to {write_summaries(result, command)}")
    elif args.cmd == "recheck-summaries":
        result = recheck_summaries(Path(args.report))
        print(json.dumps(result["by_field"], indent=2))
        print(f"report written to {write_recheck(result, command)}")
    elif args.cmd == "grounding":
        result = grounding_report()
        print(json.dumps(result, indent=2))
        print(f"report written to {write_grounding(result, command)}")
    elif args.cmd == "errors":
        result = error_analysis(Path(args.run), Path(args.dataset))
        print(json.dumps(result["counts"], indent=2))
        print(f"report written to {write_errors(result, command)}")
    elif args.cmd == "build-maccrobat":
        print(f"dataset written to {build_maccrobat()}")
    elif args.cmd == "build-grounding":
        print(f"dataset written to {build_grounding()}")
    else:
        cfg = config(fallback=True)
        testcases(args.cases, args.sleep,
                  budget=lambda n: require_budget(cfg, n, f"testcases ({n} cases)"))


if __name__ == "__main__":
    main()
