"""The extraction prompt in use loads and carries the {note} slot the extractor fills."""

from medextract.prompts import get_prompt


def test_extraction_prompt_loads():
    text = get_prompt("extraction", "final")
    assert "{note}" in text and len(text) > 200
