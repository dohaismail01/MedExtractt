"""AGBonnet/augmented-clinical-notes support: the converter and the separate
medication-reference score. Fully offline (rows are faked, no LLM)."""

import json

from eval.metrics import Accumulator
from eval.prepare_hf_dataset import agbonnet_reference, convert_agbonnet
from eval.run_eval import score_reference


def _summary(*treatments):
    return json.dumps({"symptoms": [], "treatments": list(treatments)})


def test_reference_keeps_named_treatments_and_marks_dosed_ones():
    ref = agbonnet_reference(_summary(
        {"name": "Olanzapine tablets", "dosage": "5 mg per day", "frequency": "Daily"},
        {"name": "Physiotherapy", "dosage": "None", "frequency": "None"},
        {"name": "None", "dosage": "None"},
    ))
    assert ref == {"medications": ["olanzapine tablets", "physiotherapy"],
                   "medications_dosed": ["olanzapine tablets"]}


def test_reference_rejects_invalid_or_empty_summaries():
    assert agbonnet_reference('{"treatments": [{"name": "x", "outcome": ""None""}]}') is None
    assert agbonnet_reference(_summary({"name": "None"})) is None
    assert agbonnet_reference(json.dumps({"symptoms": []})) is None


def test_convert_writes_a_seeded_sample_and_skips_unusable_rows(tmp_path):
    good = {"idx": "1", "note": "Started metformin 500 mg twice daily.",
            "summary": _summary({"name": "Metformin", "dosage": "500 mg"})}
    undosed = {"idx": "2", "note": "Underwent surgery.",
               "summary": _summary({"name": "Surgery", "dosage": "None"})}
    broken = {"idx": "3", "note": "x", "summary": "{not json"}
    rows = {0: good, 1: undosed, 2: broken, 3: dict(good, idx="4")}

    out = tmp_path / "agb.jsonl"
    n = convert_agbonnet(out, n=5, seed=1, fetch_row=rows.get, total=4)
    recs = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert n == 2 and {r["id"] for r in recs} == {"AGB1", "AGB4"}
    assert recs[0]["reference"]["medications_dosed"] == ["metformin"]

    again = tmp_path / "again.jsonl"
    convert_agbonnet(again, n=5, seed=1, fetch_row=rows.get, total=4)
    assert again.read_text(encoding="utf-8") == out.read_text(encoding="utf-8")


def test_reference_score_is_separate_from_gold_extraction():
    acc = Accumulator()
    ref = {"medications": ["olanzapine tablets", "physiotherapy", "trihexyphenidyl"],
           "medications_dosed": ["olanzapine tablets", "trihexyphenidyl"]}
    score_reference(acc, {"olanzapine", "aspirin"}, ref)
    assert (acc.ref_tp, acc.ref_fp, acc.ref_fn) == (1, 1, 1)

    report = acc.report("final", "m")
    assert report["reference_medications"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert report["reference_notes"] == 1
    assert report["extraction"] is None  # hand-labelled P/R/F1 untouched
