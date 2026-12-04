"""Re-run saved test cases through the full pipeline and overwrite their JSON.

Each file in ``examples/test_cases/`` holds the note, the rich output and the
flat ``/extract`` output under ``"flat"``. This script reads the note from each
named file, runs the live pipeline (model and ICD-10 mode from ``.env``), and
writes the new output back in the same shape.

Usage (repo root)::

    python -m eval.regen_test_cases TC01 TC11
    python -m eval.regen_test_cases TC01 TC11 --sleep 30

After a run, check ``icd10_codes[*].resolution_path``: a ``fallback:deterministic``
entry means the ICD-10 selection call hit a rate limit. Wait a minute and re-run
that case.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List

from medextract.brief import to_brief
from medextract.service import run

CASES_DIR = Path(__file__).resolve().parent.parent / "examples" / "test_cases"


def _find(case_id: str) -> Path:
    matches = sorted(CASES_DIR.glob(f"{case_id}_*.json"))
    if not matches:
        raise SystemExit(f"no test case file for {case_id} in {CASES_DIR}")
    return matches[0]


def _fallbacks(data: dict) -> List[str]:
    return [
        c.get("source_term", "?")
        for c in data.get("icd10_codes", [])
        if any(str(step).startswith("fallback:") for step in c.get("resolution_path", []))
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+", help="test case ids, e.g. TC01 TC11")
    ap.add_argument("--sleep", type=float, default=30.0,
                    help="seconds between cases (pacing for a tokens-per-minute limit)")
    args = ap.parse_args()

    for i, case_id in enumerate(args.cases):
        if i:
            time.sleep(args.sleep)
        path = _find(case_id)
        note = json.loads(path.read_text(encoding="utf-8"))["note"]
        resp = run(note)
        data = {"note": note}
        data.update(resp.model_dump(mode="json"))
        data["note"] = note
        data["flat"] = to_brief(resp)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        fb = _fallbacks(data)
        status = f"RATE-LIMIT FALLBACK on: {', '.join(fb)}" if fb else "clean (no fallback)"
        print(f"{case_id}: wrote {path.name} — {status}")


if __name__ == "__main__":
    main()
