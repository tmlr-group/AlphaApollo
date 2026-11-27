# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compatibility, layout, and lazy-import contract tests for the robotics methods facade."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from alphaapollo.workflows.setup.robotics import methods as methods_facade
from alphaapollo.workflows.setup.robotics._methods import (
    builder,
    capabilities,
    fixtures,
    identity,
    policies,
    specs,
    validation,
    workspace,
)

_FACADE = Path(methods_facade.__file__)
_PRIVATE_MODULES = (
    specs,
    workspace,
    capabilities,
    policies,
    validation,
    fixtures,
    identity,
    builder,
)
_PRIVATE_PREFIX = "alphaapollo.workflows.setup.robotics._methods."


def test_methods_facade_contains_only_reexports() -> None:
    tree = ast.parse(_FACADE.read_text(encoding="utf-8"))
    other: list[str] = []
    exported: list[str] = []
    imported: list[str] = []
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.ImportFrom):
            if node.module == "__future__":
                continue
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


def test_methods_facade_reexports_split_implementations() -> None:
    expected = {
        specs: (
            "_AgentCapabilities",
            "_AgentMethodSpec",
            "_WorkflowMethodSpec",
            "_checks_locate_service",
            "_robotics_workflow_digest",
            "_shared_vla_deployment",
            "_single_agent_workflow",
        ),
        workspace: (
            "WORKSPACE_MEMORY_AIDS",
            "WORKSPACE_SKILLS_MODES",
            "WORKSPACE_SKILLS_REQUIRE",
            "_robot_cli_options",
            "_shell_options",
            "_toolset_skills",
            "_workspace_options",
            "_workspace_skills",
            "workspace_pi_tools",
            "workspace_shell_tools",
        ),
        capabilities: (
            "_resolve_agent_capabilities",
            "_resolve_toolset_capabilities",
        ),
        policies: (
            "_agent_limits",
            "_idle_fallback",
            "_min_vla_actions",
            "_resolve_review_policy",
            "_vla_stall_policy",
        ),
        validation: (
            "_validate_agent_method_options",
            "_validate_robotics_workflow_options",
        ),
        fixtures: (
            "_FakeEvaluationMethod",
            "_build_fake_evaluation_method",
            "_build_replay_evaluation_method",
            "_fake_evaluation_method_spec",
            "_replay_method_spec",
        ),
        identity: (
            "_agent_method_identity",
            "_grounded_grasp_identity",
            "_robotics_memory_identity",
            "_vla_service_identity",
        ),
        builder: (
            "_build_evaluation_method",
            "_build_robotics_workflow_method",
            "_probe_agent_runtime",
            "_unwrap_robot_environment",
            "_with_conversation_header",
        ),
    }
    for module, names in expected.items():
        for name in names:
            assert getattr(methods_facade, name) is getattr(module, name), name


def test_private_methods_modules_form_acyclic_dag_and_never_import_facade() -> None:
    graph: dict[str, set[str]] = {}
    for module in _PRIVATE_MODULES:
        short = module.__name__.removeprefix(_PRIVATE_PREFIX)
        deps: set[str] = set()
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "alphaapollo.workflows.setup.robotics.methods"
                assert not (
                    mod == "alphaapollo.workflows.setup.robotics"
                    and any(alias.name == "methods" for alias in node.names)
                )
                if mod.startswith(_PRIVATE_PREFIX):
                    deps.add(mod.removeprefix(_PRIVATE_PREFIX))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "alphaapollo.workflows.setup.robotics.methods"
        graph[short] = deps

    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node_name: str) -> None:
        if node_name in visited:
            return
        assert node_name not in visiting, f"cycle detected at {node_name}"
        visiting.add(node_name)
        for dep in graph.get(node_name, ()):
            visit(dep)
        visiting.remove(node_name)
        visited.add(node_name)

    for name in graph:
        visit(name)


def test_methods_facade_and_private_modules_stay_bounded() -> None:
    facade_lines = len(_FACADE.read_text(encoding="utf-8").splitlines())
    assert facade_lines < 250, f"methods facade grew to {facade_lines} lines"
    for module in _PRIVATE_MODULES:
        lines = len(Path(module.__file__).read_text(encoding="utf-8").splitlines())
        assert lines < 500, f"{module.__name__} grew to {lines} lines"


def test_importing_methods_does_not_eagerly_load_perception() -> None:
    probe = (
        "import sys\n"
        "import alphaapollo.workflows.setup.robotics.methods\n"
        "assert 'alphaapollo.domains.robotics.tools.perception' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_facade_monkeypatch_seams_reach_split_modules(monkeypatch) -> None:
    seen_pi: list[tuple[object, object]] = []

    def fake_pi_tools(node: object, package: object) -> object:
        seen_pi.append((node, package))
        return None

    monkeypatch.setattr(methods_facade, "PiFileTools", fake_pi_tools)
    assert (
        workspace.workspace_pi_tools(
            {"file_tools": "pi", "node": "/usr/bin/node", "pi_package": "/opt/pi"}
        )
        is None
    )
    assert seen_pi == [("/usr/bin/node", "/opt/pi")]

    seen_digest: list[tuple[object, dict[str, object]]] = []

    def fake_digest(tool_ids: object, *_args: object, **kwargs: object) -> str:
        seen_digest.append((tool_ids, kwargs))
        return "patched-digest"

    monkeypatch.setattr(methods_facade, "workspace_interface_sha256", fake_digest)
    stub_spec = SimpleNamespace(
        workspace={"image": "sha256:" + "0" * 64},
        capabilities=SimpleNamespace(workspace_tool_ids=("read",)),
    )
    ws_id = workspace._workspace_identity(stub_spec)
    assert ws_id["interface_sha256"] == "patched-digest"
    assert seen_digest == [(("read",), {"facts_guide": False, "compaction": False})]

    sentinel = object()
    monkeypatch.setattr(
        methods_facade, "_with_conversation_header", lambda spec, toolset: (sentinel, spec, toolset)
    )
    resolved_fn = specs._facade_override(
        "_with_conversation_header", builder._with_conversation_header
    )
    assert resolved_fn("rt", "v1") == (sentinel, "rt", "v1")
