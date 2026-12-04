"""FastAPI app and routes.

POST /extract       -> flat brief schema (assignment contract)
POST /extract/rich  -> full MedExtractResponse (status + evidence offsets + ICD-10 audit trail)
POST /redact        -> PHI/PII redaction preview (privacy utility)
GET  /health        -> { status, model, prompt_version, ... }"""

from __future__ import annotations

import logging
from typing import Dict, Optional

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .. import __version__
from ..core.config import settings
from ..llm.client import LLMError, LLMTimeout
from ..safety.safety import DISCLAIMER, LogSafeNote, NoteValidationError, redact_phi
from ..core.schemas import ExtractionFailed, MedExtractResponse, to_brief
from ..core.service import run
from ..extraction.extract import PROMPT_ID


logger = logging.getLogger("medextract")
router = APIRouter()


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="invalid or missing API key")


class ExtractRequest(BaseModel):
    note: str = Field(..., description="free-text clinical note")
    include_icd10: bool = True
    include_summary: bool = True


class RedactRequest(BaseModel):
    text: str


@router.get("/health")
def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "version": __version__,
        "model": settings.model,
        "prompt_version": PROMPT_ID,  # kept for report compatibility
        "llm_provider": settings.llm_provider,
        "icd10_backend": settings.icd10_backend,
        "auth_required": bool(settings.api_key),
        "redact_input": settings.redact_input,
        "disclaimer": DISCLAIMER,
    }


def _check_size(text: str, what: str) -> None:
    """413 when the text is over the MEDEXTRACT_MAX_NOTE_BYTES cap."""
    if len(text.encode("utf-8")) > settings.max_note_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"{what} exceeds {settings.max_note_bytes} byte cap",
        )


def _run_or_http(req: ExtractRequest) -> MedExtractResponse:
    """Shared request handling for both /extract surfaces: size cap, log-safe
    logging, and the run() -> HTTP error-code mapping."""
    _check_size(req.note, "note")

    safe = LogSafeNote.from_note(req.note)  # never log the raw note
    logger.info("extract len=%d redactions=%s", safe.length, safe.redactions)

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
def extract(req: ExtractRequest, _: None = Depends(require_api_key)):
    # The API returns the assignment's exact flat schema (see schemas.to_brief).
    # The safety disclaimer is surfaced via GET /health and the UI, not inside the
    # extraction body, so the body stays exactly the required schema.
    return to_brief(_run_or_http(req))


@router.post("/extract/rich", response_model=MedExtractResponse)
def extract_rich(req: ExtractRequest, _: None = Depends(require_api_key)) -> MedExtractResponse:
    """The full internal model: each fact keeps its ``status`` and grounded
    ``evidence`` (with note offsets), and each ICD-10 suggestion keeps its
    ``confidence``, ``needs_review`` flag and ``resolution_path``. The UI uses
    this so it can show *validated* evidence rather than re-searching the note.
    Every fact here has already passed schema validation and evidence grounding.
    """
    return _run_or_http(req)


@router.post("/redact")
def redact(req: RedactRequest, _: None = Depends(require_api_key)) -> Dict[str, object]:
    _check_size(req.text, "text")
    redacted, counts = redact_phi(req.text)
    return {"redacted": redacted, "redactions": counts}


# ----------------------------------------------------------------------------
# App factory
# FastAPI app factory.
# ----------------------------------------------------------------------------

def create_app() -> FastAPI:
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
