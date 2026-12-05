"""config
Purpose: settings read from the environment / .env (pydantic-settings).
Input:   environment variables (see .env.example; defaults below)
Output:  Settings; `settings` is the shared instance
Uses LLM: no
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# The React dev server (npm --prefix frontend run dev).
DEFAULT_UI_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    # --- LLM ---
    # Extraction runs on a hosted, OpenAI-compatible chat API (e.g. Groq GPT-OSS).
    # Configure model + base URL + key via env (see .env.example). There is no
    # local or offline provider; tests inject a mocked client instead.
    llm_provider: Literal["openai_compat"] = Field(
        default="openai_compat", alias="MEDEXTRACT_LLM_PROVIDER"
    )
    model: str = Field(default="", alias="MEDEXTRACT_MODEL")
    llm_base_url: str = Field(default="", alias="MEDEXTRACT_LLM_BASE_URL")
    llm_api_key: str = Field(default="", alias="MEDEXTRACT_LLM_API_KEY")
    llm_timeout_s: float = Field(default=30.0, alias="MEDEXTRACT_LLM_TIMEOUT")
    # Output-token budget. Reasoning models (e.g. gpt-oss) spend heavily on hidden
    # reasoning; without headroom the JSON `content` can come back empty on long
    # notes. Keep this generous.
    llm_max_tokens: int = Field(default=8192, alias="MEDEXTRACT_LLM_MAX_TOKENS")
    # Transient-error resilience: retry on HTTP 429 (rate limit) and 5xx with
    # backoff, honoring a Retry-After header when the provider sends one. Groq's
    # free tier has a low tokens-per-minute cap, so a batch eval hits 429 often.
    llm_max_retries: int = Field(default=4, alias="MEDEXTRACT_LLM_MAX_RETRIES")
    llm_retry_base_delay: float = Field(default=2.0, alias="MEDEXTRACT_LLM_RETRY_BASE_DELAY")
    llm_retry_max_delay: float = Field(default=30.0, alias="MEDEXTRACT_LLM_RETRY_MAX_DELAY")

    # --- Pipeline ---
    max_repair_attempts: int = Field(default=2, alias="MAX_REPAIR_ATTEMPTS")
    fuzzy_grounding_threshold: int = Field(default=90, alias="FUZZY_GROUNDING_THRESHOLD")
    # Evidence coherence (grounding.py, step 3): the fraction of a fact's
    # content tokens that must be supported by its evidence span. Locating the
    # span in the note is necessary but not sufficient — the evidence must also
    # actually mention the extracted fact, or the fact is conservatively dropped.
    coherence_min_coverage: float = Field(default=0.5, alias="COHERENCE_MIN_COVERAGE")
    coherence_token_fuzz: int = Field(default=85, alias="COHERENCE_TOKEN_FUZZ")

    # --- ICD-10 coder ---
    max_icd10_tool_calls_per_term: int = Field(
        default=5, alias="MAX_ICD10_TOOL_CALLS_PER_TERM"
    )
    max_icd10_tool_calls_per_note: int = Field(
        default=25, alias="MAX_ICD10_TOOL_CALLS_PER_NOTE"
    )
    icd10_accept_threshold: float = Field(default=0.8, alias="ICD10_ACCEPT_THRESHOLD")
    # ICD-10 selection mode. "rag" (default): retrieve the top-k NLM candidates,
    # let the LLM pick one of them (or none), then re-validate the pick.
    # "deterministic": the original string-match coder, no LLM involved. RAG also
    # falls back to the deterministic path when no LLM client is available or the
    # LLM call itself errors.
    icd10_mode: Literal["rag", "deterministic"] = Field(
        default="rag", alias="MEDEXTRACT_ICD10_MODE"
    )
    icd10_top_k: int = Field(default=5, ge=1, le=20, alias="MEDEXTRACT_ICD10_TOP_K")
    # Minimum confidence to accept a code; below it the coder abstains. RAG mode
    # compares the LLM's confidence, deterministic mode the lexical match score.
    icd10_min_conf: float = Field(default=0.6, ge=0.0, le=1.0, alias="MEDEXTRACT_ICD10_MIN_CONF")
    # RAG query rewriting: when the selection abstains or is below
    # icd10_min_conf, the LLM proposes up to 3 ICD-10-CM search phrases with the
    # same meaning, retrieval runs again and the selection runs once more.
    # One round per term; the tool-call limits above still apply. on/off.
    icd10_rewrite: bool = Field(default=True, alias="MEDEXTRACT_ICD10_REWRITE")

    # --- Reporting ---
    # "llm" (default): the LLM writes a clinician summary and a patient summary
    # (English + Arabic) from the validated facts only; every sentence must cite
    # facts and is checked against them. "template": the deterministic summary,
    # also the fallback when the LLM fails or no sentence survives the checks.
    summary_mode: Literal["llm", "template"] = Field(
        default="llm", alias="MEDEXTRACT_SUMMARY_MODE"
    )

    # --- Safety ---
    max_note_bytes: int = Field(default=50_000, alias="MEDEXTRACT_MAX_NOTE_BYTES")
    # Default: only the local React UI may call the API from a browser. "*" must be
    # set explicitly; it lets any website's scripts use the API (and the LLM quota).
    allowed_origins: str = Field(default=DEFAULT_UI_ORIGINS, alias="MEDEXTRACT_ALLOWED_ORIGINS")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @property
    def cors_origins(self) -> List[str]:
        raw = self.allowed_origins.strip()
        if raw == "*":
            return ["*"]
        origins = [o.strip() for o in raw.split(",") if o.strip()]
        # An empty value falls back to the local UI, never to "any origin".
        return origins or DEFAULT_UI_ORIGINS.split(",")


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
