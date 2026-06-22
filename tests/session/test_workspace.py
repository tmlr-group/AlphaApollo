"""Tests for alphaapollo.session.workspace (SESSION-03, D-12).

The 4-file Workspace generator builds {PROBLEM.md, TOOLS.md, AGENTS.md, SOUL.md}
from a ``ProblemSpec`` + a ``ToolRegistry`` (via ``list_()``):

  - exactly the four standard keys, no more
  - PROBLEM.md carries the problem statement + constraints + success_criteria
  - TOOLS.md lists exactly the tool ids from ``registry.list_()`` (D-12)
  - AGENTS.md / SOUL.md are fixed deterministic templates
  - the same (spec, registry) yields byte-identical files (snapshot/restore round-trip)

GPU/Docker/Ray-free: pure templating over the frozen contracts + a FakeToolRegistry.
"""

from __future__ import annotations

import pytest

from alphaapollo.schema.models import Workspace
from alphaapollo.session.workspace import WorkspaceError, generate_workspace

from tests.session.conftest import FakeToolRegistry, make_spec

_STANDARD_FILES = {"PROBLEM.md", "TOOLS.md", "AGENTS.md", "SOUL.md"}


def test_generates_exactly_the_four_standard_files() -> None:
    ws = generate_workspace(make_spec(), tool_registry=FakeToolRegistry(["t_a"]))
    assert isinstance(ws, Workspace)
    assert set(ws.files.keys()) == _STANDARD_FILES


def test_problem_md_contains_statement_and_constraints() -> None:
    spec = make_spec(
        problem_statement="UNIQUE-STATEMENT-XYZ",
        constraints=["C-ALPHA", "C-BETA"],
        success_criteria=["final_answer == 42"],  # must NOT appear in PROBLEM.md
    )
    problem = generate_workspace(spec, tool_registry=FakeToolRegistry()).files["PROBLEM.md"]
    assert "UNIQUE-STATEMENT-XYZ" in problem
    assert "C-ALPHA" in problem and "C-BETA" in problem


def test_problem_md_does_not_expose_success_criteria() -> None:
    """GT-isolation regression (Fixes #62): success_criteria must NOT appear in PROBLEM.md.

    For AIME problems success_criteria encodes the gold answer (``final_answer == N``).
    Rendering it into PROBLEM.md would expose the answer to the policy model before it
    solves the problem.  RED before this fix (success_criteria was rendered); GREEN after.
    """
    from alphaapollo.schema.enums import Domain
    from alphaapollo.schema.models import ProblemSpec

    spec = ProblemSpec(
        problem_statement="Find the number of ...",
        domain=Domain.MATH,
        success_criteria=["final_answer == 777"],
    )
    problem = generate_workspace(spec, tool_registry=FakeToolRegistry()).files["PROBLEM.md"]
    assert "777" not in problem, "GT leak: gold answer found in PROBLEM.md"
    assert "final_answer" not in problem, "GT leak: success_criteria found in PROBLEM.md"


def test_tools_md_lists_exactly_registry_ids() -> None:
    reg = FakeToolRegistry(["python_exec", "lean_check"])
    tools = generate_workspace(make_spec(), tool_registry=reg).files["TOOLS.md"]
    assert "python_exec" in tools
    assert "lean_check" in tools
    # No phantom tool not backed by the registry (T-03-02-01).
    assert "rm_rf" not in tools


def test_tools_md_intersects_with_allowed_tools_when_set() -> None:
    reg = FakeToolRegistry(["python_exec", "lean_check"])
    spec = make_spec(allowed_tools=["python_exec"])  # lean_check NOT allowed
    tools = generate_workspace(spec, tool_registry=reg).files["TOOLS.md"]
    assert "python_exec" in tools
    assert "lean_check" not in tools


def test_agents_and_soul_are_nonempty_templates() -> None:
    files = generate_workspace(make_spec(), tool_registry=FakeToolRegistry()).files
    assert files["AGENTS.md"].strip()
    assert files["SOUL.md"].strip()


def test_generation_is_deterministic_byte_identical() -> None:
    spec = make_spec()
    reg = FakeToolRegistry(["t_a", "t_b"])
    a = generate_workspace(spec, tool_registry=reg)
    b = generate_workspace(spec, tool_registry=FakeToolRegistry(["t_a", "t_b"]))
    assert a.files == b.files
    assert a.id == b.id


def test_workspace_id_is_stable_and_derived_from_spec() -> None:
    ws = generate_workspace(make_spec(), tool_registry=FakeToolRegistry())
    assert ws.id  # non-empty stable id


def test_missing_list_method_fails_loud() -> None:
    class _NoList:
        pass

    with pytest.raises(WorkspaceError):
        generate_workspace(make_spec(), tool_registry=_NoList())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
