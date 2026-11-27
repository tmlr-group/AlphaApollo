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

"""Compatibility, layout, and bound tests for workflow config and runtime facades."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from alphaapollo.records._json import ConfigError as CanonicalConfigError
from alphaapollo.workflows import config as config_facade
from alphaapollo.workflows._config import (
    identity as config_identity,
)
from alphaapollo.workflows._config import (
    loading as config_loading,
)
from alphaapollo.workflows._config import (
    parsing as config_parsing,
)
from alphaapollo.workflows._config import (
    primitives as config_primitives,
)
from alphaapollo.workflows._config import (
    run_schema as config_run_schema,
)
from alphaapollo.workflows._config import (
    schema as config_schema,
)
from alphaapollo.workflows.setup import runtime as runtime_facade
from alphaapollo.workflows.setup._runtime import (
    backends as runtime_backends,
)
from alphaapollo.workflows.setup._runtime import (
    builder as runtime_builder,
)
from alphaapollo.workflows.setup._runtime import (
    external_session as runtime_external_session,
)
from alphaapollo.workflows.setup._runtime import (
    specs as runtime_specs,
)
from alphaapollo.workflows.setup._runtime import (
    transport as runtime_transport,
)
from alphaapollo.workflows.setup._runtime import (
    validation as runtime_validation,
)

_CONFIG_FACADE = Path(config_facade.__file__)
_CONFIG_PRIVATE_PREFIX = "alphaapollo.workflows._config."
_CONFIG_PRIVATE_MODULES = (
    config_primitives,
    config_loading,
    config_schema,
    config_run_schema,
    config_parsing,
    config_identity,
)

_RUNTIME_FACADE = Path(runtime_facade.__file__)
_RUNTIME_PRIVATE_PREFIX = "alphaapollo.workflows.setup._runtime."
_RUNTIME_PRIVATE_MODULES = (
    runtime_specs,
    runtime_transport,
    runtime_backends,
    runtime_validation,
    runtime_external_session,
    runtime_builder,
)


def _assert_acyclic_without_facade_imports(
    private_modules: tuple[ModuleType, ...],
    *,
    private_prefix: str,
    facade_module: str,
    facade_parent: str,
    facade_leaf: str,
) -> None:
    graph: dict[str, set[str]] = {}
    for module in private_modules:
        short = module.__name__.removeprefix(private_prefix)
        deps: set[str] = set()
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != facade_module, f"{module.__name__} reverse-imports {facade_module}"
                assert not (
                    mod == facade_parent and any(alias.name == facade_leaf for alias in node.names)
                ), f"{module.__name__} reverse-imports {facade_module}"
                if mod.startswith(private_prefix):
                    deps.add(mod.removeprefix(private_prefix))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != facade_module, (
                        f"{module.__name__} reverse-imports {facade_module}"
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


def _function_line_lengths(path: Path) -> list[tuple[str, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    lengths: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assert node.end_lineno is not None
            lengths.append((node.name, node.end_lineno - node.lineno + 1))
    return lengths


def test_config_facade_contains_only_reexports_and_lazy_getattr() -> None:
    tree = ast.parse(_CONFIG_FACADE.read_text(encoding="utf-8"))
    other: list[str] = []
    exported: list[str] = []
    imported: list[str] = []
    has_getattr = False
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.ImportFrom):
            if node.module in {"__future__", "typing"}:
                continue
            imported.extend(alias.asname or alias.name for alias in node.names)
            continue
        if index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            continue
        if isinstance(node, ast.Assign) and [
            target.id for target in node.targets if isinstance(target, ast.Name)
        ] == ["__all__"]:
            exported = [element.value for element in node.value.elts]  # type: ignore[attr-defined]
            continue
        if isinstance(node, ast.FunctionDef) and node.name == "__getattr__":
            has_getattr = True
            continue
        other.append(f"{type(node).__name__} at line {node.lineno}")
    assert other == []
    assert has_getattr
    assert exported
    assert set(exported) - {"BioGradingConfig"} <= set(imported)


def test_runtime_facade_contains_only_reexports() -> None:
    tree = ast.parse(_RUNTIME_FACADE.read_text(encoding="utf-8"))
    other: list[str] = []
    exported: list[str] = []
    imported: list[str] = []
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.ImportFrom):
            if node.module == "__future__":
                continue
            imported.extend(alias.asname or alias.name for alias in node.names)
            continue
        if isinstance(node, ast.Import):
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


def test_config_facade_reexports_split_implementations() -> None:
    assert config_facade.ConfigError is CanonicalConfigError
    expected = {
        config_primitives: (
            "CONFIG_VERSION",
            "_MAX_SEMANTIC_ROUTE_STATES",
            "_closed_options",
            "_mapping",
            "_non_empty_string",
            "_non_empty_string_value",
            "_positive_finite_number",
            "_positive_int",
            "_raw_int",
            "_raw_string",
            "_raw_string_tuple",
            "_reject_unknown",
            "_require_keys",
            "_require_non_empty_string",
            "_require_positive_int",
            "_resolve_path",
            "_sequence",
            "_string_tuple",
            "_validate_semantic_route_reachability",
        ),
        config_schema: (
            "EnsembleConfig",
            "ParallelWorkflowConfig",
            "RoleConfig",
            "StepConfig",
            "TransitionConfig",
            "WorkflowConfig",
        ),
        config_run_schema: (
            "DatasetConfig",
            "ExecutionConfig",
            "MemoryConfig",
            "OutputConfig",
            "ResourceConfig",
            "RunConfig",
            "ScoringConfig",
            "_nested_resource",
            "_resource_mapping",
        ),
        config_loading: (
            "_apply_override",
            "compose_config_mapping",
            "read_config_mapping",
        ),
        config_parsing: (
            "_parse_dataset",
            "_parse_memory",
            "_parse_output",
            "_parse_resource",
            "_parse_resources",
            "_reject_in_loop_grading",
            "load_run_config",
            "load_workflow_config",
            "parse_run_config",
            "parse_workflow_config",
        ),
        config_identity: (
            "_jsonable",
            "coerce_config",
            "config_digest",
            "execution_label",
            "run_config_for_cell",
        ),
    }
    for module, names in expected.items():
        for name in names:
            assert getattr(config_facade, name) is getattr(module, name), name


def test_runtime_facade_reexports_split_implementations() -> None:
    expected = {
        runtime_specs: (
            "_MATH_TOOL_AGENTS",
            "_ResolvedRuntime",
            "_configured_runtime_tools",
            "_effective_workflow_config",
            "_expand_tool_ids",
            "_external_agents",
            "_needed_runtime_keys",
            "_runtime_tool_ids",
            "_uses_pi_configured_default",
            "_validate_external_runtime_role_models",
        ),
        runtime_transport: (
            "_FakeBackend",
            "_FakeResponse",
            "_OwnedGenerationBackend",
            "_RETRY_BASE_S",
            "_RETRY_CAP_S",
            "_TRANSIENT_STATUS_CODES",
            "_generation_identity",
            "_is_transient_generation_error",
            "_last_message_content",
            "_message_content",
            "_remaining_clock_s",
            "_validate_generation_requests",
            "_validate_generation_response_identity",
        ),
        runtime_backends: (
            "_build_backend",
            "_canonical_openai_backend_type",
            "_validate_backend_options",
        ),
        runtime_validation: (
            "_validate_external_runtime_resource",
            "_validate_runtime_resource",
        ),
        runtime_external_session: (
            "_external_session_options",
            "_math_bridge_environment",
            "_merge_bridge_environment",
            "_probe_external_session",
        ),
        runtime_builder: (
            "_bind_runtime_tools",
            "_build_external_runtime",
            "_build_runtime",
        ),
    }
    for module, names in expected.items():
        for name in names:
            assert getattr(runtime_facade, name) is getattr(module, name), name


def test_private_config_and_runtime_modules_form_acyclic_dags_without_reverse_imports() -> None:
    _assert_acyclic_without_facade_imports(
        _CONFIG_PRIVATE_MODULES,
        private_prefix=_CONFIG_PRIVATE_PREFIX,
        facade_module="alphaapollo.workflows.config",
        facade_parent="alphaapollo.workflows",
        facade_leaf="config",
    )
    _assert_acyclic_without_facade_imports(
        _RUNTIME_PRIVATE_MODULES,
        private_prefix=_RUNTIME_PRIVATE_PREFIX,
        facade_module="alphaapollo.workflows.setup.runtime",
        facade_parent="alphaapollo.workflows.setup",
        facade_leaf="runtime",
    )


@pytest.mark.parametrize(
    ("facade_path", "private_modules"),
    [
        (_CONFIG_FACADE, _CONFIG_PRIVATE_MODULES),
        (_RUNTIME_FACADE, _RUNTIME_PRIVATE_MODULES),
    ],
    ids=["config", "runtime"],
)
def test_facades_private_modules_and_functions_stay_bounded(
    facade_path: Path, private_modules: tuple[ModuleType, ...]
) -> None:
    facade_lines = len(facade_path.read_text(encoding="utf-8").splitlines())
    assert facade_lines < 300, f"{facade_path.name} facade grew to {facade_lines} lines"
    for module in private_modules:
        path = Path(module.__file__)
        lines = len(path.read_text(encoding="utf-8").splitlines())
        assert lines < 500, f"{module.__name__} grew to {lines} lines"
        oversized = [
            f"{name} ({length} lines)"
            for name, length in _function_line_lengths(path)
            if length >= 120
        ]
        assert oversized == [], f"{module.__name__} has oversized functions: {oversized}"


def test_importing_config_and_runtime_preserves_lazy_dependencies() -> None:
    probe = (
        "import sys\n"
        "import alphaapollo.workflows.config as cfg\n"
        "assert 'alphadiana' not in sys.modules\n"
        "import alphaapollo.workflows.setup.runtime as rt\n"
        "assert 'alphaapollo.reasoning.agents.external' not in sys.modules\n"
        "assert cfg.CONFIG_VERSION == 1\n"
        "assert rt._ResolvedRuntime is not None\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
