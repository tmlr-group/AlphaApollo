"""Bio tool arguments obey the catalog's integer contract through real dispatch."""

import json
import math

import pytest
from pydantic import ValidationError

from alphaapollo.common.environment.bio import build_bio_tool_bridge
from alphaapollo.common.execution import ToolRequest
from alphaapollo.common.execution.tools.base import ToolError
from alphaapollo.common.execution.tools.bio import BIO_TOOL_SPECS
from alphaapollo.common.execution.tools.bio.analysis import (
    DifferentialExpressionInput,
    PathwayEnrichInput,
)
from alphaapollo.common.execution.tools.bio.database_retrieval import DatabaseRetrieveInput
from alphaapollo.common.execution.tools.registry import ToolCatalog
from tests.common.execution.tools.bio.test_analysis import (
    _AnalysisBackend,
    _call,
    _model_setup,
)

INPUTS = [
    (
        "differential_expression",
        DifferentialExpressionInput,
        "top_n",
        {"response_manifest_artifact_id": "manifest"},
        500,
    ),
    (
        "pathway_enrich",
        PathwayEnrichInput,
        "top_n",
        {"differential_expression_artifact_id": "effects"},
        100,
    ),
    (
        "bio_database_retrieve",
        DatabaseRetrieveInput,
        "max_records_per_candidate",
        {"candidate_ids": ["G1"]},
        20,
    ),
]


@pytest.mark.parametrize("tool,model,field,base,maximum", INPUTS)
@pytest.mark.parametrize("value", [1, 1.0, 5.0])
def test_integer_models_accept_catalog_integral_values(tool, model, field, base, maximum, value):
    arguments = {**base, field: value}
    request = ToolRequest(tool_id=tool, call_id="integer", arguments=arguments)
    assert not isinstance(ToolCatalog(BIO_TOOL_SPECS).resolve(request), ToolError)
    parsed = model.model_validate(arguments)
    assert type(getattr(parsed, field)) is int
    assert getattr(parsed, field) == value
    assert arguments[field] is value


@pytest.mark.parametrize("tool,model,field,base,maximum", INPUTS)
@pytest.mark.parametrize("value", [True, False, 1.5, float("inf"), float("nan"), "5", 0, -1])
def test_integer_models_preserve_strict_rejections(tool, model, field, base, maximum, value):
    arguments = {**base, field: value}
    if isinstance(value, float) and not math.isfinite(value):
        with pytest.raises(ValueError, match="finite"):
            ToolRequest(tool_id=tool, call_id="integer", arguments=arguments)
    else:
        request = ToolRequest(tool_id=tool, call_id="integer", arguments=arguments)
        assert isinstance(ToolCatalog(BIO_TOOL_SPECS).resolve(request), ToolError)
    with pytest.raises(ValidationError):
        model.model_validate(arguments)


@pytest.mark.parametrize("tool,model,field,base,maximum", INPUTS)
def test_integer_models_preserve_domain_upper_bounds(tool, model, field, base, maximum):
    assert getattr(model.model_validate({**base, field: float(maximum)}), field) == maximum
    with pytest.raises(ValidationError):
        model.model_validate({**base, field: float(maximum + 1)})


@pytest.mark.parametrize("tool", ["differential_expression", "pathway_enrich"])
def test_integral_float_reaches_scientific_backend_as_integer(tmp_path, monkeypatch, tool):
    fixture = _model_setup(tmp_path)
    seen = []
    original = _AnalysisBackend._run

    def capture(backend, request):
        seen.append(request)
        return original(backend, request)

    monkeypatch.setattr(_AnalysisBackend, "_run", capture)
    arguments = {"response_manifest_artifact_id": fixture.manifest_ref.id, "top_n": 5.0}
    if tool == "pathway_enrich":
        de = _call(fixture, "differential_expression", {**arguments, "top_n": 8})
        assert de.exit_code == 0
        arguments = {
            "differential_expression_artifact_id": json.loads(de.stdout)["artifact"]["id"],
            "top_n": 5.0,
        }
    response = _call(fixture, tool, arguments)
    assert response.exit_code == 0, response.stderr
    assert seen[-1]["tool_id"] == tool
    assert type(seen[-1]["arguments"]["top_n"]) is int
    assert seen[-1]["arguments"]["top_n"] == 5


def test_invalid_integer_attempt_still_spends_bridge_budget(tmp_path, monkeypatch):
    fixture = _model_setup(tmp_path)
    seen = []
    monkeypatch.setattr(_AnalysisBackend, "_run", lambda *args: seen.append(args))
    bridge = build_bio_tool_bridge(fixture.executor, max_tool_calls=1)

    def dispatch(value):
        return bridge.dispatch(
            {
                "id": "integer",
                "function": {
                    "name": "differential_expression",
                    "arguments": {
                        "response_manifest_artifact_id": fixture.manifest_ref.id,
                        "top_n": value,
                    },
                },
            },
            fixture.context,
        )

    invalid = dispatch(1.5)
    assert invalid.response is not None
    assert json.loads(invalid.response.stderr)["error"]["code"] == "invalid_arguments"
    assert invalid.record is not None
    assert dispatch(5.0).refusal_code is not None
    assert seen == []
