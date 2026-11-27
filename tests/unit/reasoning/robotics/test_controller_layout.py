"""Compatibility and layout tests for the split planning.controller facade."""

from __future__ import annotations

import ast
from pathlib import Path

from alphaapollo.domains.robotics import planning
from alphaapollo.domains.robotics.planning import controller
from alphaapollo.domains.robotics.planning._controller import (
    deadline,
    phases,
    runner,
    schemas,
    validation,
)

_FACADE = Path(controller.__file__)
_PRIVATE_MODULES = (schemas, deadline, validation, phases, runner)


def test_controller_facade_contains_only_reexports() -> None:
    tree = ast.parse(_FACADE.read_text(encoding="utf-8"))
    other: list[str] = []
    exported: list[str] = []
    for index, node in enumerate(tree.body):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, ast.Assign) and [
            target.id for target in node.targets if isinstance(target, ast.Name)
        ] == ["__all__"]:
            exported = [element.value for element in node.value.elts]  # type: ignore[attr-defined]
            continue
        other.append(f"{type(node).__name__} at line {node.lineno}")
    assert other == []
    assert exported
    assert set(exported) == set(controller.__all__)


def test_controller_facade_reexports_split_implementations() -> None:
    schema_names = (
        "ActionAttemptEvidence",
        "ActionEvidence",
        "ActionPhase",
        "DriverAttemptEvidence",
        "DriverDecision",
        "DriverRequest",
        "DriverStopReason",
        "EpisodeFailureStage",
        "EpisodeOutcome",
        "EpisodeResult",
        "EpisodeSpec",
        "EpisodeValidity",
        "InteractiveRoboticsEvaluationMethod",
        "RoboticsEvaluationMethod",
    )
    for name in schema_names:
        assert getattr(controller, name) is getattr(schemas, name), name
        assert getattr(planning, name) is getattr(schemas, name), name

    assert controller.run_robot_episode is runner.run_robot_episode
    assert planning.run_robot_episode is runner.run_robot_episode
    assert controller.iterate_robot_episode is runner.iterate_robot_episode
    assert controller._project_policy_evidence is phases._project_policy_evidence
    assert controller.signal is deadline.signal
    assert controller.uuid4 is runner.uuid4


def test_private_controller_modules_do_not_import_facade() -> None:
    for module in _PRIVATE_MODULES:
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "alphaapollo.domains.robotics.planning.controller"
                assert not (
                    mod == "alphaapollo.domains.robotics.planning"
                    and any(alias.name == "controller" for alias in node.names)
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "alphaapollo.domains.robotics.planning.controller"


def test_controller_private_modules_are_documented_in_planning_readme() -> None:
    readme = (_FACADE.parent / "README.md").read_text(encoding="utf-8")
    for name in (
        "controller.py",
        "_controller/__init__.py",
        "_controller/schemas.py",
        "_controller/deadline.py",
        "_controller/validation.py",
        "_controller/phases.py",
        "_controller/runner.py",
    ):
        assert name in readme
