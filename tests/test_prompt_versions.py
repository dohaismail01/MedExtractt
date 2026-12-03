"""Every extraction prompt version (V1-V3 kept for the prompt comparison, Final
in use) loads and carries the {note} slot the extractor fills."""

import pytest

from medextract.prompts import get_prompt


@pytest.mark.parametrize("version", ["v1", "v2", "v3", "final"])
def test_extraction_prompt_version_loads(version):
    text = get_prompt("extraction", version)
    assert "{note}" in text and len(text) > 200


def test_compare_prompts_imports():
    from eval import compare_prompts
    assert compare_prompts.VERSIONS == ["v1", "v2", "v3", "final"]
