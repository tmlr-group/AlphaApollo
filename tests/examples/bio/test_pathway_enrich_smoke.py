from __future__ import annotations

import pytest

from examples.bio.pathway_enrich_smoke import _tool_call_arguments


def test_tool_call_arguments_accepts_runtime_json_and_mapping_forms() -> None:
    expected = {"differential_expression_artifact_id": "artifact-1", "top_n": 2}

    assert _tool_call_arguments(expected) == expected
    assert (
        _tool_call_arguments('{"differential_expression_artifact_id":"artifact-1","top_n":2}')
        == expected
    )


def test_tool_call_arguments_rejects_non_object_json() -> None:
    with pytest.raises(ValueError, match="must decode to an object"):
        _tool_call_arguments('["artifact-1"]')
