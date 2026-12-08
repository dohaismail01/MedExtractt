"""api
Purpose: the FastAPI app (uvicorn medextract.api:app).
         POST /extract       -> flat JSON (the brief's schema + patient_summary {en, ar})
         POST /extract/rich  -> full result: status, evidence offsets, ICD-10 audit
                                trail, summary sentences with their fact citations
         GET  /health        -> status, model, disclaimer
         CORS allows only the local UI unless MEDEXTRACT_ALLOWED_ORIGINS says otherwise.
Input:   a JSON request {note, include_icd10, include_summary}
Output:  JSON; 413/422/502/504 on errors
Uses LLM: yes, through the pipeline
"""

from __future__ import annotations

import logging
from typing import Dict

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import __version__
from .config import settings
from .llm import LLMError, LLMTimeout
from .safety import DISCLAIMER, NoteValidationError
from .extraction import PROMPT_ID
from .schemas import ExtractionFailed, MedExtractResponse, to_brief
from .service import run


logger = logging.getLogger("medextract")
router = APIRouter()


class ExtractRequest(BaseModel):
    """Body of POST /extract and /extract/rich: the note plus two optional steps."""

    note: str = Field(..., description="free-text clinical note")
    include_icd10: bool = True
    include_summary: bool = True


@router.get("/health")
def health() -> Dict[str, object]:
    """Liveness check plus the configuration a report needs (model, modes, disclaimer)."""
    return {
        "status": "ok",
        "version": __version__,
        "model": settings.model,
        "prompt_version": PROMPT_ID,  # kept for report compatibility
        "llm_provider": settings.llm_provider,
        "summary_mode": settings.summary_mode,
        "icd10_rewrite": settings.icd10_rewrite,
        "disclaimer": DISCLAIMER,
    }


def _run_or_http(req: ExtractRequest) -> MedExtractResponse:
    """Shared request handling for both /extract surfaces: size cap, logging
    (length only, never the note) and the run() -> HTTP error-code mapping."""
    if len(req.note.encode("utf-8")) > settings.max_note_bytes:
        raise HTTPException(status_code=413,
                            detail=f"note exceeds {settings.max_note_bytes} byte cap")
    logger.info("extract len=%d", len(req.note))

    try:
        return run(
            req.note, include_icd10=req.include_icd10, include_summary=req.include_summary
        )
    except NoteValidationError as e:
        raise HTTPException(status_code=422,
                            detail={"error": "validation_failed", "details": [str(e)]})
    except ExtractionFailed as e:
        raise HTTPException(status_code=422,
                            detail={"error": "validation_failed", "details": e.details})
    except LLMTimeout:
        raise HTTPException(status_code=504, detail={"error": "llm_timeout"})
    except LLMError as e:
        # provider rejected the request or returned an error (e.g. a transient
        # 400/5xx or rate limit) — surface a clean 502 rather than a raw 500.
        logger.warning("llm_error: %s", e)
        raise HTTPException(status_code=502, detail={"error": "llm_error"})


@router.post("/extract")
def extract(req: ExtractRequest):
    """Run the pipeline and return the brief's flat JSON schema."""
    # The API returns the assignment's exact flat schema (see schemas.to_brief).
    # The safety disclaimer is surfaced via GET /health and the UI, not inside the
    # extraction body, so the body stays exactly the required schema.
    return to_brief(_run_or_http(req))


@router.post("/extract/rich", response_model=MedExtractResponse)
def extract_rich(req: ExtractRequest) -> MedExtractResponse:
    """The full internal model: each fact keeps its ``status`` and grounded
    ``evidence`` (with note offsets), and each ICD-10 suggestion keeps its
    ``confidence``, ``needs_review`` flag and ``resolution_path``. The UI uses
    this so it can show *validated* evidence rather than re-searching the note.
    Every fact here has already passed schema validation and evidence grounding.
    """
    return _run_or_http(req)


def create_app() -> FastAPI:
    """Build the FastAPI app: logging level, CORS for the allowed origins, routes."""
    logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
    app = FastAPI(
        title="MedExtract",
        version=__version__,
        description="Structured clinical-note extraction and ICD-10 code suggestions.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()
