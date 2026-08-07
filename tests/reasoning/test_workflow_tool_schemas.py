"""Config-driven tool-schema attachment (#143 M3-Z).

A role sees the seven public schemas only when the tool condition is active and
that role was granted a public tool. ``python_code`` grants stay the internal tag
path and advertise nothing, so every pre-existing config keeps its exact
behavior.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from alphaapollo.common.execution.tools import INTERNAL_PYTHON_TOOL_ID, PUBLIC_TOOL_IDS
from alphaapollo.common.generation import GenerationRequest, GenerationResponse
from alphaapollo.reasoning.session import build_store
from alphaapollo.reasoning.workflows import (
    EvaluationConfig,
    RoleConfig,
    ToolConfig,
    WorkflowConfig,
    WorkflowConfigError,
    build_vanilla_workflow,
)
from alphaapollo.reasoning.workflows.fakes import ScriptedBackend
from alphaapollo.schema import Domain, ProblemView


class RecordingBackend:
    """A ScriptedBackend that also keeps the requests it was given."""

    def __init__(self, text: str) -> None:
        self._inner = ScriptedBackend(text)
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        return self._inner.generate(request)

    @property
    def tool_names(self) -> list[str]:
        return [tool["function"]["name"] for tool in self.requests[0].tools]


def _config(*, solver: tuple[str, ...], verifier: tuple[str, ...]) -> WorkflowConfig:
    return WorkflowConfig(
        solver=RoleConfig(backend="fake"),
        verifier=RoleConfig(backend="fake"),
        tools=ToolConfig(solver=solver, verifier=verifier),
        evaluation=EvaluationConfig(conditions=("no_tool", "python_code"), k=1),
        max_rounds=1,
    )


def _run(config: WorkflowConfig, condition: str, tmp_path: Path) -> tuple[RecordingBackend, ...]:
    solver = RecordingBackend("answer is \\boxed{4}")
    verifier = RecordingBackend("looks right\nVERDICT: PASS")
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    workflow = build_vanilla_workflow(
        config,
        condition=condition,
        session_id="m3z",
        store=store,
        solver_backend=solver,  # type: ignore[arg-type]
        verifier_backend=verifier,  # type: ignore[arg-type]
    )
    workflow.run(ProblemView(statement="What is 2+2?", domain=Domain.MATH))
    store.close()
    return solver, verifier


# ---------------------------------------------------------------------------
# grants
# ---------------------------------------------------------------------------


def test_a_public_tool_may_be_granted_alongside_the_tag_path() -> None:
    tools = ToolConfig(solver=("python_code", "bash"), verifier=("python_code",))

    assert tools.public_tools("solver") == ("bash",)
    assert tools.public_tools("verifier") == ()


def test_public_tools_come_back_in_catalog_order() -> None:
    tools = ToolConfig(solver=("ls", "bash", "read"), verifier=())

    assert tools.public_tools("solver") == tuple(
        tool_id for tool_id in PUBLIC_TOOL_IDS if tool_id in {"ls", "bash", "read"}
    )


def test_runtime_tools_map_the_compatibility_grant_to_its_internal_id() -> None:
    tools = ToolConfig(solver=("read", "python_code", "bash"), verifier=("ls",))

    assert tools.runtime_tools("solver") == (INTERNAL_PYTHON_TOOL_ID, "read", "bash")
    assert tools.runtime_tools("verifier") == ("ls",)


def test_an_unknown_tool_name_is_still_refused() -> None:
    with pytest.raises(WorkflowConfigError, match="unknown tool 'sudo'"):
        ToolConfig(solver=("sudo",), verifier=())


# ---------------------------------------------------------------------------
# what reaches the model
# ---------------------------------------------------------------------------


def test_a_granted_public_tool_is_advertised_to_that_role_only(tmp_path: Path) -> None:
    solver, verifier = _run(
        _config(solver=("python_code", "bash"), verifier=("python_code",)),
        "python_code",
        tmp_path,
    )

    assert solver.tool_names == ["bash"]
    assert verifier.requests[0].tools == ()


def test_a_python_code_only_config_advertises_nothing(tmp_path: Path) -> None:
    """The pre-M3-Z default must behave exactly as it did."""
    solver, verifier = _run(
        _config(solver=("python_code",), verifier=("python_code",)),
        "python_code",
        tmp_path,
    )

    assert solver.requests[0].tools == ()
    assert verifier.requests[0].tools == ()


def test_the_no_tool_condition_advertises_nothing_even_when_granted(tmp_path: Path) -> None:
    solver, verifier = _run(
        _config(solver=("bash",), verifier=("bash",)),
        "no_tool",
        tmp_path,
    )

    assert solver.requests[0].tools == ()
    assert verifier.requests[0].tools == ()


def test_the_internal_python_entry_is_never_advertised(tmp_path: Path) -> None:
    solver, _ = _run(
        _config(solver=("python_code", "bash", "read"), verifier=()),
        "python_code",
        tmp_path,
    )

    assert "python" not in solver.tool_names
    assert solver.tool_names == ["read", "bash"]
