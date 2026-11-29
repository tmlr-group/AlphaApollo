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

"""Compatibility and layout contract tests for the split external Pi facade."""

from __future__ import annotations

import ast
from pathlib import Path

from alphaapollo.reasoning.agents.external import agents as external_agents
from alphaapollo.reasoning.agents.external.agents import pi as pi_facade
from alphaapollo.reasoning.agents.external.agents._pi import (
    config,
    events,
    failure,
    observation,
    options,
    postprocess,
    probes,
    session,
    stream,
)

_FACADE = Path(pi_facade.__file__)
_PRIVATE_MODULES = (
    config,
    options,
    events,
    stream,
    probes,
    observation,
    postprocess,
    failure,
    session,
)
_PRIVATE_PREFIX = "alphaapollo.reasoning.agents.external.agents._pi."


def test_pi_facade_contains_only_reexports() -> None:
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
    assert sorted(exported) == sorted(
        [
            "AUDIT_ENV",
            "CONTEXT_ENV",
            "CONVERSATION_HEADER",
            "CONVERSATION_ID_ENV",
            "EXTENSION_PATH",
            "IMAGE_HISTORY_ENV",
            "IMAGE_HISTORY_SLACK_ENV",
            "INITIAL_CONTENT_ENV",
            "MODEL_CALLS_ENV",
            "RUN_ID_ENV",
            "SAMPLING_ENV",
            "SERVERS_ENV",
            "TOKENIZE_TIMEOUT_ENV",
            "CodexViaPiSession",
            "PiConfiguredDefaultIdentity",
            "PiContextExhausted",
            "PiSession",
            "parse_mode_json",
            "probe_pi_cli_version",
            "probe_pi_configured_default",
            "probe_pi_model_api",
        ]
    )


def test_pi_facade_reexports_split_implementations() -> None:
    expected = {
        config: (
            "AUDIT_ENV",
            "CONTEXT_ENV",
            "CONTINUE_LIMIT_ENV",
            "CONVERSATION_HEADER",
            "CONVERSATION_ID_ENV",
            "EXACT_SYSTEM_ENV",
            "EXTENSION_PATH",
            "IMAGE_HISTORY_ENV",
            "IMAGE_HISTORY_SLACK_ENV",
            "INITIAL_CONTENT_ENV",
            "MODEL_CALLS_ENV",
            "PI_DEFAULT_COMPACTION",
            "RUN_ID_ENV",
            "SAMPLING_ENV",
            "SERVERS_ENV",
            "TOKENIZE_TIMEOUT_ENV",
            "PiContextExhausted",
            "_CONTEXT_BUDGET_PREFIX",
            "_request_options_failure",
            "pi_compaction_settings",
        ),
        events: ("_tool_result_event",),
        observation: ("_MAX_INITIAL_CONTENT_BYTES", "time"),
        probes: (
            "PiConfiguredDefaultIdentity",
            "probe_pi_cli_version",
            "probe_pi_configured_default",
            "probe_pi_model_api",
            "subprocess",
        ),
        session: ("CodexViaPiSession", "PiSession"),
        stream: ("parse_mode_json",),
    }
    for module, names in expected.items():
        for name in names:
            assert getattr(pi_facade, name) is getattr(module, name), name

    assert external_agents.PiSession is session.PiSession
    assert external_agents.CodexViaPiSession is session.CodexViaPiSession


def test_private_pi_modules_form_acyclic_dag_and_never_import_facade() -> None:
    graph: dict[str, set[str]] = {}
    for module in _PRIVATE_MODULES:
        short = module.__name__.removeprefix(_PRIVATE_PREFIX)
        deps: set[str] = set()
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != pi_facade.__name__, f"{module.__name__} must not import facade"
                assert not (
                    mod == external_agents.__name__
                    and any(alias.name == "pi" for alias in node.names)
                ), f"{module.__name__} must not import facade"
                if mod.startswith(_PRIVATE_PREFIX):
                    deps.add(mod.removeprefix(_PRIVATE_PREFIX))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != pi_facade.__name__, (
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


def test_pi_facade_and_private_modules_stay_bounded() -> None:
    facade_lines = len(_FACADE.read_text(encoding="utf-8").splitlines())
    assert facade_lines < 150, f"pi.py facade grew to {facade_lines} lines"
    for module in _PRIVATE_MODULES:
        source = Path(module.__file__).read_text(encoding="utf-8")
        lines = len(source.splitlines())
        assert lines < 500, f"{module.__name__} grew to {lines} lines"
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                span = (node.end_lineno or node.lineno) - node.lineno + 1
                assert span < 120, f"{module.__name__}.{node.name} grew to {span} lines"


def test_pi_extension_path_resolves_to_packaged_bridge_extension() -> None:
    expected = _FACADE.parent.parent / "bridge" / "pi_extension.ts"
    assert pi_facade.EXTENSION_PATH.resolve() == expected.resolve()
    assert pi_facade.EXTENSION_PATH.is_file()
