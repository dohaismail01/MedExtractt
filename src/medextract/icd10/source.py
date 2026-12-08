"""icd10.source
Purpose: search and validate ICD-10-CM codes with the public NLM Clinical Table
         Search Service. On any network error it returns nothing, so the coder
         abstains. Only the term is sent, never the note. No ICD-10-PCS source.
Input:   a term or a code
Output:  Candidate list / True-False
Uses LLM: no
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Protocol

import httpx
from rapidfuzz import fuzz


@dataclass
class Candidate:
    """One ICD-10 code returned by a search, with its description and match score."""
    code: str
    description: str
    score: float  # 0..1


def _nlm_score(query: str, name: str) -> float:
    """Confidence for an NLM candidate. Parentheticals (e.g. "(primary)") are
    stripped so they don't distort the match; exact name match -> 1.0."""
    n = re.sub(r"\(.*?\)", "", name).lower().strip()
    n = re.sub(r"\s+", " ", n)
    if query == n:
        return 1.0
    return round(fuzz.token_sort_ratio(query, n) / 100.0, 3)


class Icd10Source(Protocol):
    """What the coder needs from an ICD-10 backend: search, lookup, validate."""
    supports_pcs: bool

    def search(self, query: str, code_type: str = "CM", limit: int = 5) -> List[Candidate]: ...
    def lookup(self, code: str) -> Optional[Candidate]: ...
    def validate(self, code: str) -> bool: ...


class NlmOnlineSource:
    """Online ICD-10-CM lookup via the NLM Clinical Table Search Service.

    Public US National Library of Medicine API (no key, no auth):
    https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search

    Online-only: on any network/HTTP error the call returns nothing (search ->
    [], lookup -> None, validate -> False), so the coder abstains rather than
    inventing or serving local data. ICD-10-CM (diagnosis) only; ``supports_pcs``
    is False because there is no comparable free online ICD-10-PCS service.
    """

    supports_pcs = False
    _URL = "https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search"

    def __init__(self, timeout: float = 8.0) -> None:
        """``timeout``: seconds per HTTP request to the NLM service."""
        self.timeout = timeout

    def _get(self, params: dict) -> Optional[list]:
        """Return the NLM response array, or None on any failure."""
        try:
            resp = httpx.get(self._URL, params=params, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError):
            return None

    def search(self, query: str, code_type: str = "CM", limit: int = 5) -> List[Candidate]:
        """Up to ``limit`` ICD-10-CM codes matching ``query``, best match first.
        Returns [] for PCS (no online PCS service) or when the service fails."""
        if code_type != "CM":
            return []  # no online ICD-10-PCS service; coder abstains on procedures
        data = self._get({"terms": query, "sf": "code,name", "df": "code,name",
                          "maxList": max(limit, 7)})
        if data is None:
            return []  # service unreachable -> no candidates -> coder abstains
        # shape: [total, [codes], null|hash, [[code, name], ...]]
        pairs = data[3] if len(data) > 3 and isinstance(data[3], list) else []
        q = query.lower().strip()
        cands: List[Candidate] = []
        for row in pairs:
            if not row:
                continue
            code, name = row[0], (row[1] if len(row) > 1 else "")
            cands.append(Candidate(code=code, description=name, score=_nlm_score(q, name)))
        # token_sort_ratio differentiates candidates (unlike token_set_ratio, which
        # returns 1.0 for any subset match); a generic single-word term stays below
        # the accept threshold so the coder flags it needs_review rather than
        # over-committing to one of many plausible codes.
        cands.sort(key=lambda c: c.score, reverse=True)
        return cands[:limit]

    def lookup(self, code: str) -> Optional[Candidate]:
        """The candidate for exactly this code, or None if NLM does not know it."""
        data = self._get({"terms": code, "sf": "code", "df": "code,name", "maxList": 7})
        if data is None:
            return None
        pairs = data[3] if len(data) > 3 and isinstance(data[3], list) else []
        target = code.upper().strip()
        for row in pairs:
            if row and row[0].upper() == target:
                return Candidate(code=row[0], description=row[1] if len(row) > 1 else "", score=1.0)
        return None

    def validate(self, code: str) -> bool:
        """True if the code exists in ICD-10-CM."""
        return self.lookup(code) is not None


def get_source() -> Icd10Source:
    """The ICD-10 backend. Online-only: always the live NLM Clinical Table Search
    Service. There is no local backend or fallback by design (the coder's mission
    is to search online); tests inject a fake source instead of hitting the network."""
    return NlmOnlineSource()


# ----------------------------------------------------------------------------
# Retrieval tools
# Tool definitions exposed to the ICD-10 coder.
#
# Thin wrappers over the source adapter. Each call is counted by the coder so the
# per-term and per-note bounds are enforced. No LLM calls happen here.
# ----------------------------------------------------------------------------

class Icd10Tools:
    """The source wrapped as the coder's tools; counts every call for the budgets."""
    def __init__(self, source: Icd10Source) -> None:
        self.source = source
        self.calls = 0

    @property
    def supports_pcs(self) -> bool:
        """True if the source can search ICD-10-PCS procedure codes."""
        return self.source.supports_pcs

    def search_codes(self, query: str, code_type: str = "CM", limit: int = 5) -> List[Candidate]:
        """Counted search."""
        self.calls += 1
        return self.source.search(query, code_type=code_type, limit=limit)

    def validate_code(self, code: str) -> bool:
        """Counted validation."""
        self.calls += 1
        return self.source.validate(code)
