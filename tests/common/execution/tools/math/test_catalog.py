from __future__ import annotations

from typing import Any

import pytest

import alphaapollo.common.execution.tools as public_tools
from alphaapollo.common.execution import ExecutionContext, ExecutionRuntime, ToolRequest
from alphaapollo.common.execution.tools import (
    ToolCallRecord,
    ToolCatalog,
    get_tool_spec,
    list_tool_specs,
)
from alphaapollo.common.execution.tools.gateway import ExecutionPolicy
from alphaapollo.common.execution.tools.math import (
    MATH_TOOL_DESCRIPTORS,
    MATH_TOOL_IDS,
    MATH_TOOL_PRESET_IDS,
    MATH_TOOL_PRESETS,
    MATH_TOOL_SPECS,
    PYTHON_EXECUTE_SPEC,
    PYTHON_EXECUTE_TOOL_ID,
    PythonExecuteTool,
    expand_math_tool_ids,
    get_math_tool_descriptor,
    get_math_tool_spec,
    list_math_tool_specs,
    math_bridge_environment_names,
    math_bridge_limits,
    math_tool_failure_guidance,
)


class _Backend:
    def __init__(self) -> None:
        self.commands: list[str] = []

    def exec(self, command: str) -> ToolCallRecord:
        self.commands.append(command)
        return ToolCallRecord(tool_id="bash", stdout="42\n")

    def copy_out(self, container_path: str, host_dest: str) -> None:
        return None

    def release(self) -> None:
        return None


class _Manager:
    def __init__(self) -> None:
        self.backend = _Backend()
        self.acquisitions: list[dict[str, Any]] = []

    def acquire(self, kind: str, **kwargs: Any) -> _Backend:
        self.acquisitions.append({"kind": kind, **kwargs})
        return self.backend


def _request(*, timeout: float | None = None) -> ToolRequest:
    arguments: dict[str, Any] = {"code": "6 * 7"}
    if timeout is not None:
        arguments["timeout"] = timeout
    return ToolRequest(
        call_id="python-public",
        tool_id=PYTHON_EXECUTE_TOOL_ID,
        arguments=arguments,
        source="openai_tool_call",
    )


def test_math_catalog_has_six_stable_model_visible_ids() -> None:
    assert MATH_TOOL_IDS == (
        "python_execute",
        "cgal_surface_remesh",
        "matlab_execute",
        "sage_execute",
        "regina_inspect",
        "regina_propose_or_apply",
    )
    assert tuple(spec.tool_id for spec in list_math_tool_specs()) == MATH_TOOL_IDS
    assert all(spec.model_visible for spec in MATH_TOOL_SPECS)
    assert get_math_tool_spec(PYTHON_EXECUTE_TOOL_ID) is PYTHON_EXECUTE_SPEC
    assert PYTHON_EXECUTE_SPEC.source == "AlphaApollo v2 compatibility contract"
    assert public_tools.MATH_TOOL_IDS == MATH_TOOL_IDS
    assert public_tools.PYTHON_EXECUTE_TOOL_ID == PYTHON_EXECUTE_TOOL_ID
    assert public_tools.PythonExecuteTool is PythonExecuteTool


def test_math_descriptors_cover_the_catalog_and_name_execution_boundaries() -> None:
    assert tuple(MATH_TOOL_DESCRIPTORS) == MATH_TOOL_IDS
    assert tuple(item.spec for item in MATH_TOOL_DESCRIPTORS.values()) == MATH_TOOL_SPECS
    assert get_math_tool_descriptor("python_execute").execution_kind == "sandbox"
    assert get_math_tool_descriptor("cgal_surface_remesh").execution_kind == "container"
    assert get_math_tool_descriptor("matlab_execute").execution_kind == "persistent_engine"
    assert get_math_tool_descriptor("sage_execute").execution_kind == "host_subprocess"
    assert get_math_tool_descriptor("regina_inspect").execution_kind == "host_subprocess"
    assert public_tools.MATH_TOOL_DESCRIPTORS is MATH_TOOL_DESCRIPTORS


def test_math_descriptors_derive_bridge_limits_and_environment_allowlist() -> None:
    assert math_bridge_limits(("read", "python_execute")) == (None, None)
    assert math_bridge_limits(("read", "cgal_surface_remesh", "sage_execute")) == (
        600.0,
        4,
    )
    assert math_bridge_limits(("preset-math-all",)) == (600.0, 4)


def test_math_presets_expand_to_one_ordered_explicit_allowlist() -> None:
    assert MATH_TOOL_PRESET_IDS == (
        "preset-math-all",
        "preset-math-compute",
        "preset-math-geometry",
        "preset-math-topology",
    )
    assert MATH_TOOL_PRESETS["preset-math-all"] == MATH_TOOL_IDS
    assert expand_math_tool_ids(
        ("read", "preset-math-topology", "python_execute", "regina_inspect")
    ) == (
        "read",
        "regina_inspect",
        "regina_propose_or_apply",
        "python_execute",
    )
    assert public_tools.MATH_TOOL_PRESETS is MATH_TOOL_PRESETS

    with pytest.raises(KeyError, match="unknown Math tool preset.*available presets"):
        expand_math_tool_ids(("preset-math-unknown",))


def test_each_math_tool_has_deterministic_failure_guidance() -> None:
    guidance = math_tool_failure_guidance(("read", "preset-math-all"))

    assert tuple(guidance) == MATH_TOOL_IDS
    assert all(message.strip() for message in guidance.values())
    assert "Podman" in guidance["python_execute"]
    assert "fresh output path" in guidance["cgal_surface_remesh"]
    assert "licensed MATLAB" in guidance["matlab_execute"]
    assert "ALPHAAPOLLO_SAGE_COMMAND" in guidance["sage_execute"]
    assert "complete state" in guidance["regina_inspect"]
    assert "Enumerate first" in guidance["regina_propose_or_apply"]
    assert math_bridge_environment_names(("matlab_execute", "sage_execute")) == (
        "ALPHAAPOLLO_SAGE_COMMAND",
        "LD_LIBRARY_PATH",
        "LM_LICENSE_FILE",
        "MATLABROOT",
        "MLM_LICENSE_FILE",
        "PYTHONPATH",
    )


def test_public_python_schema_is_closed_and_legacy_python_stays_internal() -> None:
    catalog = ToolCatalog((*list_tool_specs(include_internal=True), *MATH_TOOL_SPECS))

    assert catalog.resolve(_request()) is PYTHON_EXECUTE_SPEC
    assert get_tool_spec("python").model_visible is False
    assert PYTHON_EXECUTE_SPEC.parameters["additionalProperties"] is False


def test_agent_visible_math_specs_explain_runtime_and_verifier_boundaries() -> None:
    descriptions = {spec.tool_id: spec.description for spec in MATH_TOOL_SPECS}

    assert all(description.startswith("Use ") for description in descriptions.values())
    assert all("Requires " in description for description in descriptions.values())
    assert all("Verifier" in description for description in descriptions.values())
    assert "fresh interpreter" in descriptions["python_execute"]
    assert "not the external Agent workspace" in descriptions["python_execute"]
    assert "most recent simple assignment" in descriptions["python_execute"]
    assert "alphaapollo-cgal-remesh:6.1.1" in descriptions["cgal_surface_remesh"]
    assert "four total calls" in descriptions["cgal_surface_remesh"]
    assert "persistent Engine" in descriptions["matlab_execute"]
    assert "fresh Sage process" in descriptions["sage_execute"]
    assert "no hidden interpreter or file state" in descriptions["regina_inspect"]
    assert "Enumerate first" in descriptions["regina_propose_or_apply"]
    assert all(
        "Example" in description or "Start with" in description
        for description in descriptions.values()
    )

    cgal = get_math_tool_spec("cgal_surface_remesh")
    properties = cgal.parameters["properties"]
    assert "upper 55% of z" in properties["focus"]["description"]
    assert "not the output face count" in properties["batch_faces"]["description"]
    assert "average edge length" in properties["target_edge_scale"]["description"]

    for spec in MATH_TOOL_SPECS:
        function = spec.to_openai_tool()["function"]
        assert function["name"] == spec.tool_id
        assert function["description"] == spec.description


def test_public_python_adapter_accepts_function_call_ingress() -> None:
    backend = _Backend()

    result = PythonExecuteTool().execute(backend, _request())

    assert result.tool_id == PYTHON_EXECUTE_TOOL_ID
    assert result.stdout == "42\n"
    assert len(backend.commands) == 1
    assert backend.commands[0].startswith("python -c ")


def test_execution_runtime_can_add_public_python_without_changing_legacy_defaults() -> None:
    manager = _Manager()
    runtime = ExecutionRuntime(
        sandbox_manager=manager,  # type: ignore[arg-type]
        catalog=ToolCatalog((*list_tool_specs(include_internal=True), PYTHON_EXECUTE_SPEC)),
        additional_tools=(PythonExecuteTool(),),
    )

    result = runtime.invoke(_request(timeout=2.5), ExecutionContext(session_id="public-python"))

    assert isinstance(result, ToolCallRecord)
    assert result.tool_id == PYTHON_EXECUTE_TOOL_ID
    assert result.args == {"code": "6 * 7", "timeout": 2.5}
    assert result.stdout == "42\n"
    assert result.sandbox["network"] is False
    assert manager.acquisitions[0]["profile"].timeout_seconds == 2.5


def test_public_python_invalid_timeout_is_rejected_before_sandbox_acquisition() -> None:
    manager = _Manager()
    runtime = ExecutionRuntime(
        sandbox_manager=manager,  # type: ignore[arg-type]
        catalog=ToolCatalog((*list_tool_specs(include_internal=True), PYTHON_EXECUTE_SPEC)),
        additional_tools=(PythonExecuteTool(),),
    )
    request = ToolRequest(
        call_id="bad-timeout",
        tool_id=PYTHON_EXECUTE_TOOL_ID,
        arguments={"code": "1 + 1", "timeout": -1},
    )

    result = runtime.invoke(request, ExecutionContext(session_id="public-python"))

    assert result.code == "invalid_arguments"
    assert manager.acquisitions == []


def test_strict_policy_accepts_the_public_python_requested_timeout() -> None:
    request = _request(timeout=2.5)

    denial = ExecutionPolicy(require_timeout=True).authorize(
        request,
        ExecutionContext(session_id="strict-public-python"),
        PYTHON_EXECUTE_SPEC,
    )

    assert denial is None
