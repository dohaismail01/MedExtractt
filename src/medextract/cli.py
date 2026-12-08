"""cli
Purpose: run the pipeline on one note and write the flat JSON of /extract.
           medextract --note "Severe chest pain. Hx hypertension." -o out.json
           medextract --file note.txt          # -> outputs/note.json
Input:   --note TEXT or --file PATH; -o OUT; --no-icd10
Output:  a JSON file
Uses LLM: yes, through the pipeline
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .safety import NoteValidationError
from .schemas import ExtractionFailed, to_brief
from .service import run


def main() -> None:
    """Parse the arguments, run the pipeline on the note and save the flat JSON."""
    ap = argparse.ArgumentParser(description="Extract a clinical note to JSON.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--note", help="note text")
    src.add_argument("--file", help="path to a note text file")
    ap.add_argument("-o", "--out", help="output JSON path (default: outputs/<name>.json)")
    ap.add_argument("--no-icd10", action="store_true", help="skip ICD-10 suggestions")
    args = ap.parse_args()

    note = args.note if args.note else Path(args.file).read_text(encoding="utf-8")
    try:
        resp = run(note, include_icd10=not args.no_icd10)
    except NoteValidationError as e:
        raise SystemExit(f"invalid note: {e}")
    except ExtractionFailed as e:
        raise SystemExit(f"extraction failed after repair: {e}")

    if args.out:
        out = Path(args.out)
    else:
        stamp = datetime.now(timezone.utc).strftime("extract_%Y%m%dT%H%M%SZ")
        out = Path("outputs") / f"{Path(args.file).stem if args.file else stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_brief(resp), indent=2, ensure_ascii=False)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"saved -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
