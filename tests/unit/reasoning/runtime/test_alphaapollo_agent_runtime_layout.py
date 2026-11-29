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

"""Compatibility and layout contract tests for the alphaapollo_agent_runtime facade."""

from __future__ import annotations

import ast
from pathlib import Path

from alphaapollo.reasoning import agents as agents_pkg
from alphaapollo.reasoning.agents import alphaapollo_agent_runtime as facade
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime import (
    contracts,
    environment_batch,
    generation,
    observations,
    runtime,
    turns,
)
from alphaapollo.reasoning.agents.native_scheduling import NativeSchedulingOptions

_FACADE = Path(facade.__file__)
_PRIVATE_PREFIX = "alphaapollo.reasoning.agents._alphaapollo_agent_runtime."
_PRIVATE_MODULES = (contracts, observations, generation, environment_batch, turns, runtime)


def test_alphaapollo_agent_runtime_facade_contains_only_reexports() -> None:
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


def test_alphaapollo_agent_runtime_facade_reexports_split_implementations() -> None:
    expected = {
        contracts: (
            "EnvironmentProjector",
            "_EnvironmentBatch",
            "_EnvironmentInit",
            "_EnvironmentProjectionSource",
            "_EnvironmentTransition",
            "_GenerationBatch",
            "_normalize_init",
            "_normalize_messages",
            "_normalize_transition",
            "_require_projector",
            "_validate_tasks",
        ),
        observations: (
            "_OMITTED_IMAGES_TEXT",
            "_episode_schemas",
            "_index_tool_schemas",
            "_uses_episode_schemas",
            "_window_image_history",
        ),
        generation: (
            "_align_transitions",
            "_content_of",
            "_generation_group_id",
            "_is_cancellation",
            "_terminate_slots_once",
            "_termination_reason",
            "_validate_generation_requests",
            "_validate_generation_responses",
        ),
        environment_batch: ("_PerSlotEnvironmentBatch",),
        runtime: ("AlphaApolloAgentRuntime",),
    }
    for module, names in expected.items():
        for name in names:
            assert getattr(facade, name) is getattr(module, name), name

    assert facade.NativeSchedulingOptions is NativeSchedulingOptions
    for name in ("AlphaApolloAgentRuntime", "EnvironmentProjector", "NativeSchedulingOptions"):
        assert getattr(agents_pkg, name) is getattr(facade, name), name


def test_private_native_runtime_modules_form_acyclic_dag_and_never_import_facade() -> None:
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
                    mod == "alphaapollo.reasoning.agents"
                    and any(alias.name == "alphaapollo_agent_runtime" for alias in node.names)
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


def test_alphaapollo_agent_runtime_modules_and_functions_stay_bounded() -> None:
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


def test_alphaapollo_agent_runtime_split_is_documented_in_reasoning_readme() -> None:
    readme = (_FACADE.parents[1] / "README.md").read_text(encoding="utf-8")
    for name in (
        "alphaapollo_agent_runtime.py",
        "_alphaapollo_agent_runtime/",
        "contracts.py",
        "observations.py",
        "generation.py",
        "environment_batch.py",
        "turns.py",
        "runtime.py",
    ):
        assert name in readme, f"{name} missing from alphaapollo/reasoning/README.md"
