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

"""Compatibility and layout contract tests for the episode_workspace facade."""

from __future__ import annotations

import ast
from pathlib import Path

from alphaapollo.tool_execution.tools import episode_workspace as facade
from alphaapollo.tool_execution.tools._episode_workspace import (
    executor,
    guides,
    mounts,
    policy,
    shell_tools,
)
from alphaapollo.tool_execution.tools.readonly_podman import WorkspaceRefusal

_FACADE = Path(facade.__file__)
_PRIVATE_PREFIX = "alphaapollo.tool_execution.tools._episode_workspace."
_PRIVATE_MODULES = (guides, policy, mounts, shell_tools, executor)


def test_episode_workspace_facade_contains_only_reexports() -> None:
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
    assert exported
    assert set(exported) == set(facade.__all__)


def test_episode_workspace_facade_reexports_split_implementations() -> None:
    expected = {
        guides: (
            "COMPACTION_GUIDE",
            "EPISODE_SPECS",
            "FACTS_GUIDE",
            "ROBOT_MODULE_GUIDE",
            "ROBOT_STOP_GUIDE",
            "SHELL_GUIDE",
            "WORKSPACE_README",
            "WORKSPACE_TOOL_IDS",
            "compaction_guide",
            "interface_sha256",
            "workspace_readme",
        ),
        policy: (
            "AGENT_AREA_MAX_BYTES",
            "AGENT_AREA_MAX_ENTRIES",
            "AGENT_AREA_MIN_FREE_BYTES",
            "_CGROUP_CONTROLLERS",
            "_CITED_CALL",
            "_HARD_STOP_S",
            "_IDLE_UNDUMPABLE",
            "_LIMIT_FALLBACKS",
            "_PI_OUTPUT_BYTES",
            "_WATCH_INTERVAL_S",
            "_open_agent_root",
            "_open_directory",
            "agent_area_usage",
            "remove_entry",
        ),
        mounts: ("_BOUNDED_CORE", "_WORKER"),
        executor: ("PodmanEpisodeWorkspaceExecutor",),
    }
    for module, names in expected.items():
        for name in names:
            assert getattr(facade, name) is getattr(module, name), name
    assert facade.WorkspaceRefusal is WorkspaceRefusal


def test_private_episode_workspace_modules_form_acyclic_dag_and_never_import_facade() -> None:
    graph: dict[str, set[str]] = {}
    for module in _PRIVATE_MODULES:
        short = module.__name__.removeprefix(_PRIVATE_PREFIX)
        deps: set[str] = set()
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != facade.__name__, f"{module.__name__} must not import facade"
                assert not (
                    mod == "alphaapollo.tool_execution.tools"
                    and any(alias.name == "episode_workspace" for alias in node.names)
                ), f"{module.__name__} must not import facade"
                if mod.startswith(_PRIVATE_PREFIX):
                    deps.add(mod.removeprefix(_PRIVATE_PREFIX))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != facade.__name__, (
                        f"{module.__name__} must not import facade"
                    )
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


def test_episode_workspace_modules_and_functions_stay_bounded() -> None:
    facade_lines = len(_FACADE.read_text(encoding="utf-8").splitlines())
    assert facade_lines < 150, f"facade grew to {facade_lines} lines"
    for module in _PRIVATE_MODULES:
        source = Path(module.__file__).read_text(encoding="utf-8")
        lines = len(source.splitlines())
        assert lines < 500, f"{module.__name__} grew to {lines} lines"
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                span = (node.end_lineno or node.lineno) - node.lineno + 1
                assert span < 120, (
                    f"{module.__name__}.{node.name} grew to {span} lines (limit < 120)"
                )


def test_episode_workspace_worker_paths_and_facade_watch_monkeypatch(monkeypatch) -> None:
    tools_dir = _FACADE.parent
    assert mounts._WORKER.resolve() == (tools_dir / "_episode_worker.py").resolve()
    assert mounts._BOUNDED_CORE.resolve() == (tools_dir / "_bounded_write_worker.py").resolve()
    assert mounts._READONLY_CORE.resolve() == (tools_dir / "_readonly_worker.py").resolve()
    assert mounts._WORKER.is_file()
    assert mounts._BOUNDED_CORE.is_file()
    assert mounts._READONLY_CORE.is_file()

    monkeypatch.setattr(facade, "AGENT_AREA_MAX_ENTRIES", 42)
    monkeypatch.setattr(facade, "_WATCH_INTERVAL_S", 0.05)
    _, max_entries, _, interval_s, _ = policy.agent_area_watch_bounds()
    assert max_entries == 42
    assert interval_s == 0.05
