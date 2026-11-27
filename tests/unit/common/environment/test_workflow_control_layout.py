# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Compatibility and layout contract tests for the split workflow_control facade."""

from __future__ import annotations

import ast
from pathlib import Path

from alphaapollo.domains.robotics.environment import workflow_control as wf_facade
from alphaapollo.domains.robotics.environment._workflow_control import (
    clusters,
    config,
    controller,
    messages,
    moves,
    state,
)

_FACADE = Path(wf_facade.__file__)
_PRIVATE_MODULES = (
    clusters,
    config,
    controller,
    messages,
    moves,
    state,
)


def test_workflow_control_facade_contains_only_reexports() -> None:
    tree = ast.parse(_FACADE.read_text(encoding="utf-8"))
    other: list[str] = []
    exported: list[str] = []
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.ImportFrom):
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
    assert exported == [
        "WORKFLOW_CONTROL_IMPLEMENTATION_SHA256",
        "WORKFLOW_CONTROL_VERSION",
        "WorkflowControlConfig",
        "WorkflowTelemetryController",
        "parse_workflow_control_config",
    ]


def test_workflow_control_facade_reexports_split_implementations() -> None:
    assert wf_facade.WORKFLOW_CONTROL_VERSION is config.WORKFLOW_CONTROL_VERSION
    assert (
        wf_facade.WORKFLOW_CONTROL_IMPLEMENTATION_SHA256
        is config.WORKFLOW_CONTROL_IMPLEMENTATION_SHA256
    )
    assert wf_facade.WorkflowControlConfig is config.WorkflowControlConfig
    assert wf_facade.parse_workflow_control_config is config.parse_workflow_control_config
    assert wf_facade._STALL_POS_ERROR_M is config._STALL_POS_ERROR_M
    assert wf_facade.WorkflowTelemetryController is controller.WorkflowTelemetryController


def test_workflow_control_private_modules_do_not_import_facade() -> None:
    for module in _PRIVATE_MODULES:
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.endswith("environment.workflow_control"), (
                    f"{module.__name__} must not import facade {node.module}"
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.endswith("environment.workflow_control"), (
                        f"{module.__name__} must not import facade {alias.name}"
                    )


def test_workflow_control_modules_and_functions_stay_focused_and_bounded() -> None:
    facade_lines = len(_FACADE.read_text(encoding="utf-8").splitlines())
    assert facade_lines < 60, f"workflow_control facade grew to {facade_lines} lines"
    for module in _PRIVATE_MODULES:
        source = Path(module.__file__).read_text(encoding="utf-8")
        lines = len(source.splitlines())
        assert lines < 500, f"{module.__name__} grew to {lines} lines"
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                span = (node.end_lineno or node.lineno) - node.lineno + 1
                assert span <= 120, f"{module.__name__}.{node.name} grew to {span} lines"
