"""Core
Purpose: settings, data models and the pipeline that calls every engine in order.
Input:   a clinical note (str) and optional Settings
Output:  MedExtractResponse (rich) or, via to_brief, the flat JSON of /extract
Uses LLM: no (it calls the engines that do)
Files:   config.py — settings from environment / .env
         schemas.py — Pydantic models and to_brief (flat output shaping)
         service.py — run(note): safety -> extraction -> grounding -> icd10 -> reporting
"""

# Re-exported lazily: other engines import core.config and core.schemas, so an
# eager import of service.py here would create an import cycle.
__all__ = ["run", "Settings", "get_settings", "MedExtractResponse", "to_brief"]


def __getattr__(name):
    if name == "run":
        from .service import run
        return run
    if name in ("Settings", "get_settings"):
        from . import config
        return getattr(config, name)
    if name in ("MedExtractResponse", "to_brief"):
        from . import schemas
        return getattr(schemas, name)
    raise AttributeError(name)
