"""Interfaces
Purpose: the ways to call the pipeline: HTTP API and command line.
Input:   a note in a JSON request (API) or from --note / --file / stdin (CLI)
Output:  the flat JSON (/extract, CLI) or the rich JSON (/extract/rich)
Uses LLM: no (through the pipeline)
Files:   api.py — FastAPI app: /extract, /extract/rich, /redact, /health
         cli.py — command-line entry point (medextract)
"""

# Re-exported lazily so that importing the CLI does not build the FastAPI app.
__all__ = ["app", "main"]


def __getattr__(name):
    if name == "app":
        from .api import app
        return app
    if name == "main":
        from .cli import main
        return main
    raise AttributeError(name)
