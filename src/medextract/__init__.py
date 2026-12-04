"""MedExtract: clinical note -> validated structured JSON + ICD-10 code suggestions.

Pipeline (service.run): safety -> extraction -> grounding -> icd10 -> reporting.
Single-file modules: config, schemas, service, llm, grounding, safety, api, cli.
Folders (engines with their own prompt or data file): extraction, icd10, reporting.
"""

__version__ = "0.2.0"
