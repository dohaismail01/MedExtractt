"""Evaluation scripts: consistency and grounding metrics."""

from eval.consistency_eval import aggregate, jaccard, note_consistency
from eval.grounding_eval import evaluate


def test_grounding_robustness_perfect_on_curated_set():
    report = evaluate()
    assert report["cases"] >= 16
    assert report["false_accept"] == 0, report["failures"]   # no unsupported fact kept
    assert report["false_reject"] == 0, report["failures"]   # no supported fact dropped
    assert report["rejection_rate"] == 1.0
    assert report["retention_rate"] == 1.0


def _out(symptoms, codes, urgency="low", conf=0.9, cc="cough"):
    return {
        "chief_complaint": cc, "symptoms": symptoms, "diagnosis": ["pneumonia"],
        "medical_history": [], "procedures": [], "follow_up": None,
        "medications": [{"name": "azithromycin", "dose": None, "frequency": None, "duration": None}],
        "summary": "s", "risk_indicators": [], "urgency": urgency,
        "icd10_codes": [{"diagnosis": "pneumonia", "code": c, "confidence": conf} for c in codes],
    }


def test_consistency_metrics():
    assert jaccard(frozenset(), frozenset()) == 1.0
    assert jaccard(frozenset({"a", "b"}), frozenset({"b", "c"})) == 1 / 3

    same = note_consistency([_out(["cough", "fever"], ["J18.9"])] * 3)
    assert same["identical"] and same["icd10_same_codes"] and same["urgency_same"]
    assert all(v == 1.0 for v in same["fields"].values())
    assert same["distinct_outputs"] == 1

    # Run 3 drops "fever", picks no code, flips urgency; run 2 only changes confidence.
    varied = note_consistency([
        _out(["cough", "fever"], ["J18.9"]),
        _out(["Cough", "fever"], ["J18.9"], conf=0.8),
        _out(["cough"], [], urgency="high"),
    ])
    # symptoms pairs: (1,2)=1.0, (1,3)=0.5, (2,3)=0.5 -> mean 2/3 (case-insensitive)
    assert abs(varied["fields"]["symptoms"] - 2 / 3) < 1e-9
    assert abs(varied["fields"]["urgency"] - 1 / 3) < 1e-9
    assert varied["fields"]["diagnosis"] == 1.0
    assert not varied["icd10_same_codes"] and not varied["urgency_same"]
    assert not varied["identical"]

    conf_only = note_consistency([_out(["cough"], ["J18.9"]), _out(["cough"], ["J18.9"], conf=0.7)])
    assert not conf_only["identical"] and conf_only["identical_ignoring_icd10_confidence"]

    agg = aggregate([same, varied, {"runs": 1}])  # single-run note is not scored
    assert agg["notes_scored"] == 2
    assert agg["fully_identical_rate"] == 0.5
    assert agg["icd10_code_set_agreement"] == 0.5
    assert agg["urgency_agreement"] == 0.5

