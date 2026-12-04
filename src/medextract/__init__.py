"""MedExtract - clinical note -> validated structured JSON + ICD-10 candidates.

One folder per engine: core, llm, extraction, grounding, icd10, reporting,
safety, interfaces. core/schemas.py is the single source of truth for data shapes.
"""

__version__ = "0.2.0"
