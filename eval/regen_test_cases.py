"""Re-runs saved test cases through the live pipeline and overwrites their outputs.
Run: python -m eval.regen_test_cases TC01 TC11 [--sleep 30]
Writes: examples/test_cases.json (the named cases only)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List

from medextract.core.schemas import to_brief
from medextract.core.service import run

CASES_FILE = Path(__file__).resolve().parent.parent / "examples" / "test_cases.json"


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

    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    for case_id in args.cases:
        if case_id not in cases:
            raise SystemExit(f"no test case {case_id} in {CASES_FILE}")
    for i, case_id in enumerate(args.cases):
        if i:
            time.sleep(args.sleep)
        note = cases[case_id]["input"]
        resp = run(note)
        data = resp.model_dump(mode="json")
        data["flat"] = to_brief(resp)
        cases[case_id] = {"input": note, "output": data}
        # write after each case so a later failure keeps the earlier results
        CASES_FILE.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        fb = _fallbacks(data)
        status = f"RATE-LIMIT FALLBACK on: {', '.join(fb)}" if fb else "clean (no fallback)"
        print(f"{case_id}: updated {CASES_FILE.name} — {status}")


if __name__ == "__main__":
    main()
