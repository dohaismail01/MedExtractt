"""Build the real-note eval set from HuggingFace ``AGBonnet/augmented-clinical-notes``.

The dataset (MIT licence) has 30,000 published case reports from PMC-Patients
(column ``note``), each with a structured ``summary`` written by GPT-4. This
script writes a fixed random sample (same ``--seed`` -> same notes) to
``eval/datasets/augmented_clinical_notes.jsonl``, one ``{"id", "note",
"reference"}`` per line.

``reference`` holds medication names taken from the summary's ``treatments``
list. It is not hand-checked gold, so run_eval scores it separately
(``reference_medications``) and never mixes it into the hand-labelled
``extraction`` P/R/F1. Rows whose summary is not valid JSON (some are not), or
that list no treatment with a dose or frequency, are skipped.

    python -m eval.prepare_hf_dataset                # 30 notes, seed 42
    python -m eval.prepare_hf_dataset --limit 50 --seed 7

Rows are read one at a time from the public HF datasets-server API over httpx;
no extra library is needed.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import httpx

ROOT = Path(__file__).resolve().parent
DATASETS = ROOT / "datasets"
OUT = DATASETS / "augmented_clinical_notes.jsonl"
_API = "https://datasets-server.huggingface.co/rows"
AGBONNET = "AGBonnet/augmented-clinical-notes"
AGBONNET_ROWS = 30_000


def _real(value: object) -> bool:
    return isinstance(value, str) and value.strip().lower() not in ("", "none", "n/a")


def agbonnet_reference(summary: str) -> Optional[Dict[str, List[str]]]:
    """Medication reference from one GPT-4 summary, or None when the summary is
    not valid JSON or lists no named treatment.

    ``medications``: every named treatment (used for precision).
    ``medications_dosed``: treatments with a dosage or frequency, which are
    almost always drugs (used for recall; undosed entries include surgery,
    physiotherapy and similar, which the extractor does not list as medications).
    """
    try:
        data = json.loads(summary)
    except (TypeError, ValueError):
        return None
    treatments = data.get("treatments") if isinstance(data, dict) else None
    if not isinstance(treatments, list):
        return None
    names, dosed = [], []
    for t in treatments:
        if not isinstance(t, dict) or not _real(t.get("name")):
            continue
        name = t["name"].strip().lower()
        if name not in names:
            names.append(name)
        if (_real(t.get("dosage")) or _real(t.get("frequency"))) and name not in dosed:
            dosed.append(name)
    if not names:
        return None
    return {"medications": names, "medications_dosed": dosed}


def _agbonnet_row(offset: int) -> Optional[Dict]:
    """One row from the datasets-server API, waiting out its rate limit (429)."""
    params = {"dataset": AGBONNET, "config": "default", "split": "train",
              "offset": offset, "length": 1}
    delay = 5.0
    for _ in range(6):
        r = httpx.get(_API, params=params, timeout=60)
        if r.status_code not in (429, 500, 502, 503, 504):
            break
        time.sleep(delay)
        delay = min(delay * 2, 60.0)
    r.raise_for_status()
    time.sleep(0.5)  # stay well under the API's request rate
    rows = r.json().get("rows", [])
    return rows[0]["row"] if rows else None


def convert_agbonnet(out: Path, n: int, seed: int = 42,
                     fetch_row: Callable[[int], Optional[Dict]] = _agbonnet_row,
                     total: int = AGBONNET_ROWS) -> int:
    """Write a fixed random sample of ``n`` usable notes; returns how many."""
    order = random.Random(seed).sample(range(total), total)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("w", encoding="utf-8") as f:
        for offset in order:
            if written >= n:
                break
            row = fetch_row(offset)
            if not row or not (row.get("note") or "").strip():
                continue
            ref = agbonnet_reference(row.get("summary", ""))
            if ref is None or not ref["medications_dosed"]:
                continue
            rec = {"id": f"AGB{row.get('idx', offset)}", "note": row["note"].strip(),
                   "reference": ref}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=30, help="number of notes to write")
    ap.add_argument("--seed", type=int, default=42, help="sampling seed")
    ap.add_argument("--out", default=str(OUT), help="output JSONL path")
    args = ap.parse_args()

    out = Path(args.out)
    count = convert_agbonnet(out, args.limit, args.seed)
    print(f"wrote {count} notes -> {out}")
    print(f"run:  python -m eval.run_eval --dataset {out} --icd10-mode rag")


if __name__ == "__main__":
    main()
