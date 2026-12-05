"""Test isolation.

The suite must be hermetic: no test may call a real LLM or the NLM service. A
developer's local .env points the pipeline at a real LLM (e.g. Groq), so the
settings below are set BEFORE ``medextract.config`` is imported (environment
variables win over .env), and fixtures inject a mocked LLM client and a fake
ICD-10 source.
"""

import json
import os

# The product requires a real LLM (there is no offline heuristic provider). Point
# the config at a dummy openai_compat endpoint so Settings validate; every test
# then injects a mocked client (see the `mock_llm` fixture), so no test ever makes
# a real LLM call.
os.environ["MEDEXTRACT_LLM_PROVIDER"] = "openai_compat"
os.environ["MEDEXTRACT_MODEL"] = "test-model"
os.environ["MEDEXTRACT_LLM_BASE_URL"] = "http://test.invalid/v1"
# Pipeline-level tests script the *extraction* output only, so the ICD-10 stage
# runs in deterministic mode by default here. RAG selection is tested directly
# with its own mocked client (tests/test_icd10.py).
os.environ["MEDEXTRACT_ICD10_MODE"] = "deterministic"
# Likewise the summary stage uses the template summary by default here; the
# generated (LLM) summaries are tested with their own scripted output
# (tests/test_pipeline.py, "generated summaries").
os.environ["MEDEXTRACT_SUMMARY_MODE"] = "template"

import pytest

from medextract.icd10.source import Candidate


# The ICD-10 coder is online-only (NLM) in production; there is no local backend.
# For hermetic tests we inject this deterministic fake source instead of hitting
# the network — it maps a handful of clinical terms to their real CM codes.
_FAKE_CM = {
    "hypertension": ("I10", "Essential (primary) hypertension"),
    "htn": ("I10", "Essential (primary) hypertension"),
    "myocardial infarction": ("I21.9", "Acute myocardial infarction, unspecified"),
    "acute myocardial infarction": ("I21.9", "Acute myocardial infarction, unspecified"),
    "atrial fibrillation": ("I48.91", "Unspecified atrial fibrillation"),
    "afib": ("I48.91", "Unspecified atrial fibrillation"),
    "pneumonia": ("J18.9", "Pneumonia, unspecified organism"),
    "asthma": ("J45.909", "Unspecified asthma, uncomplicated"),
    "type 2 diabetes": ("E11.9", "Type 2 diabetes mellitus without complications"),
    "diabetes": ("E11.9", "Type 2 diabetes mellitus without complications"),
    "copd": ("J44.9", "Chronic obstructive pulmonary disease, unspecified"),
    "sepsis": ("A41.9", "Sepsis, unspecified organism"),
    "stroke": ("I63.9", "Cerebral infarction, unspecified"),
}


class FakeIcd10Source:
    """Deterministic, offline stand-in for NlmOnlineSource. CM only (no PCS),
    matching production: procedures abstain because there is no online PCS source."""

    supports_pcs = False

    def __init__(self, table=None):
        self.table = table if table is not None else _FAKE_CM
        self._codes = {c.upper(): (c, d) for c, d in self.table.values()}

    def search(self, query, code_type="CM", limit=5):
        if code_type != "CM":
            return []  # no online PCS -> abstain
        q = " ".join(query.lower().split())
        if q in self.table:
            code, desc = self.table[q]
            return [Candidate(code, desc, 1.0)]
        # loose containment match (lower score) so unknown terms return nothing
        for alias, (code, desc) in self.table.items():
            if alias in q or q in alias:
                return [Candidate(code, desc, 0.85)]
        return []

    def lookup(self, code):
        r = self._codes.get(code.upper())
        return Candidate(r[0], r[1], 1.0) if r else None

    def validate(self, code):
        return bool(code) and code.upper() in self._codes


@pytest.fixture(autouse=True)
def _offline_icd10(monkeypatch):
    """No test may hit the network for ICD-10. Any coder built via get_source()
    (e.g. inside service.run) gets the deterministic FakeIcd10Source."""
    from medextract.icd10 import coder as coder_mod
    monkeypatch.setattr(coder_mod, "get_source", lambda: FakeIcd10Source())


class ScriptedClient:
    """Deterministic LLM double that returns a fixed sequence of raw responses.

    Lets a test inject exact (including hallucinated / malformed) model output so
    the pipeline's validation, grounding, and repair behavior can be asserted
    without a real model. The last response repeats if the loop asks for more.
    """

    name = "scripted"

    def __init__(self, outputs):
        self.outputs = [o if isinstance(o, str) else json.dumps(o) for o in outputs]
        self.calls = 0

    def complete(self, system, user):
        out = self.outputs[min(self.calls, len(self.outputs) - 1)]
        self.calls += 1
        return out


_DEFAULT_OUTPUT = "{}"  # a valid but empty extraction


@pytest.fixture(autouse=True)
def mock_llm(monkeypatch):
    """No test makes a real LLM call. ``service.get_client`` is patched to
    return a ScriptedClient. Returns a setter ``mock_llm(*outputs)`` so a test can
    supply the exact model output(s) it needs; unset, the LLM returns an empty
    (but valid) extraction."""
    from medextract import service

    state = {"client": ScriptedClient([_DEFAULT_OUTPUT])}
    monkeypatch.setattr(service, "get_client", lambda cfg=None, **kw: state["client"])

    def set_output(*outputs):
        state["client"] = ScriptedClient(list(outputs) or [_DEFAULT_OUTPUT])
        return state["client"]

    return set_output


@pytest.fixture
def scripted_run(mock_llm):
    """Return ``run_with(note, outputs, **kwargs)`` that runs the real
    pipeline with a ScriptedClient (built from ``outputs``) standing in for the LLM."""
    from medextract import service

    def run_with(note, outputs, **kwargs):
        client = mock_llm(*outputs)
        resp = service.run(note, **kwargs)
        return resp, client

    return run_with
