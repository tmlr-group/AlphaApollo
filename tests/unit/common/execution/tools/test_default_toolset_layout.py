"""Compatibility and layout tests for the split default_toolset facade."""

from __future__ import annotations

import ast
from dataclasses import fields
from pathlib import Path

from alphaapollo.domains.robotics.tools import default_toolset as dt
from alphaapollo.domains.robotics.tools._default_toolset import (
    constants,
    geometry,
    locate,
    motion,
    prompts,
    specs,
    toolset,
)

_FACADE = Path(dt.__file__)
_PRIVATE_DIR = _FACADE.parent / "_default_toolset"


def test_default_toolset_facade_contains_only_reexports() -> None:
    tree = ast.parse(_FACADE.read_text(encoding="utf-8"))
    other: list[str] = []
    exported: list[str] = []
    imported: list[str] = []
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.ImportFrom):
            imported.extend(alias.asname or alias.name for alias in node.names)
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
    assert sorted(exported) == sorted(imported)


def test_default_toolset_facade_reexports_split_implementations() -> None:
    assert dt.ToolBehavior is constants.ToolBehavior
    assert dt.toolset_behavior is constants.toolset_behavior
    assert dt.TOOL_SPECS is specs.TOOL_SPECS
    assert dt.FINISH_SPEC is specs.FINISH_SPEC
    assert dt.SPECS_BY_TOOLSET is specs.SPECS_BY_TOOLSET
    assert dt.ToolsetResponse is specs.ToolsetResponse
    assert dt.validate_tool_ids is specs.validate_tool_ids
    assert dt.validate_general_tool_ids is specs.validate_general_tool_ids
    assert dt.InlineSkill is prompts.InlineSkill
    assert dt.system_prompt is prompts.system_prompt
    assert dt.is_system_prompt is prompts.is_system_prompt
    assert dt.toolset_identity is prompts.toolset_identity
    assert dt.site_pose is geometry.site_pose
    assert dt.site_rotation is geometry.site_rotation
    assert dt.link_target is geometry.link_target
    assert dt.move_budget is geometry.move_budget
    assert dt.triangulate_marks is geometry.triangulate_marks
    assert dt.auto_correct_marks is geometry.auto_correct_marks
    assert dt.outline_from_points is geometry.outline_from_points
    assert dt.SingleViewClient is locate.SingleViewClient
    assert dt.SingleViewServiceError is locate.SingleViewServiceError
    assert dt.service_identity is locate.service_identity
    assert dt.DefaultToolset is toolset.DefaultToolset


def test_private_implementation_modules_do_not_import_facade() -> None:
    for module in (constants, specs, prompts, geometry, locate, motion, toolset):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "tools.default_toolset" not in source
        assert "import default_toolset" not in source


def test_tool_behavior_has_no_unread_vla_flags() -> None:
    names = {field.name for field in fields(dt.ToolBehavior)}
    assert "vla_native_instruction" not in names
    assert "vla_phase_interrupts" not in names
    assert "vla_keep_policy_grip" in names


def test_locate_shares_single_triangulate_pair_helper() -> None:
    source = Path(locate.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls_by_fn: dict[str, list[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            calls_by_fn[node.name] = [
                call.func.id
                for call in ast.walk(node)
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            ]
    assert "_triangulate_pair" in calls_by_fn["execute_locate"]
    assert "_triangulate_pair" in calls_by_fn["_locate_pairs"]
    assert "triangulate_marks" not in calls_by_fn["execute_locate"]
    assert "triangulate_marks" not in calls_by_fn["_locate_pairs"]
    assert "triangulate_marks" in calls_by_fn["_triangulate_pair"]
