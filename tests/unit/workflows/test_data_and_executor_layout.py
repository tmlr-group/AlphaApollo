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

"""Compatibility, layout, and bound tests for workflow data and executor facades."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from alphaapollo.integrations.hebe import training_export as training_export_module
from alphaapollo.records.trajectory.metrics import (
    TrajectoryEvidenceError as CanonicalTrajectoryEvidenceError,
)
from alphaapollo.records.workflow.checkpoints import (
    IncrementalWorkflowRecorder as CanonicalIncrementalWorkflowRecorder,
)
from alphaapollo.records.workflow.models import (
    WorkflowInput as CanonicalWorkflowInput,
)
from alphaapollo.records.workflow.models import (
    WorkflowResult as CanonicalWorkflowResult,
)
from alphaapollo.records.workflow.storage import (
    agent_trajectory_record as canonical_agent_trajectory_record,
)
from alphaapollo.records.workflow.storage import (
    persist_results as canonical_persist_results,
)
from alphaapollo.workflows import data as data_facade
from alphaapollo.workflows import executor as executor_facade
from alphaapollo.workflows import scoring as scoring_module
from alphaapollo.workflows._data import (
    gold as data_gold,
)
from alphaapollo.workflows._data import (
    loaders as data_loaders,
)
from alphaapollo.workflows._data import (
    projection as data_projection,
)
from alphaapollo.workflows._data import (
    tool_events as data_tool_events,
)
from alphaapollo.workflows._executor import (
    engine as executor_engine,
)
from alphaapollo.workflows._executor import (
    prompts as executor_prompts,
)
from alphaapollo.workflows._executor import (
    recovery as executor_recovery,
)
from alphaapollo.workflows._executor import (
    state as executor_state,
)

_DATA_FACADE = Path(data_facade.__file__)
_DATA_PRIVATE_PREFIX = "alphaapollo.workflows._data."
_DATA_PRIVATE_MODULES = (
    data_loaders,
    data_gold,
    data_tool_events,
    data_projection,
)

_EXECUTOR_FACADE = Path(executor_facade.__file__)
_EXECUTOR_PRIVATE_PREFIX = "alphaapollo.workflows._executor."
_EXECUTOR_PRIVATE_MODULES = (
    executor_state,
    executor_prompts,
    executor_recovery,
    executor_engine,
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


@pytest.mark.parametrize(
    "facade_path",
    [_DATA_FACADE, _EXECUTOR_FACADE],
    ids=["data", "executor"],
)
def test_facades_contain_only_reexports(facade_path: Path) -> None:
    tree = ast.parse(facade_path.read_text(encoding="utf-8"))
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
    assert set(exported) <= set(imported)


def test_data_facade_reexports_split_implementations() -> None:
    assert data_facade.TrajectoryEvidenceError is CanonicalTrajectoryEvidenceError
    assert data_facade.IncrementalWorkflowRecorder is CanonicalIncrementalWorkflowRecorder
    assert data_facade.WorkflowInput is CanonicalWorkflowInput
    assert data_facade.WorkflowResult is CanonicalWorkflowResult
    assert data_facade.agent_trajectory_record is canonical_agent_trajectory_record
    assert data_facade.persist_results is canonical_persist_results
    expected = {
        data_loaders: (
            "InputDataError",
            "_DECODABLE_ENVELOPES",
            "_decode_task_payload",
            "_filter_split",
            "_read_input_records",
            "_read_json_records",
            "_read_jsonl_records",
            "_read_parquet_records",
            "_record_mappings",
            "_records_to_inputs",
            "_task_payloads",
            "load_prepared_inputs",
            "validate_inputs",
        ),
        data_gold: (
            "Cell",
            "_PUBLIC_TASK_METADATA_KEYS",
            "_public_task_metadata",
            "align_public_inputs_with_private_gold",
            "expand_cells",
        ),
        data_projection: (
            "_TOKEN_COUNT_KEYS",
            "_is_token_count",
            "_response_token_count",
            "_step_trajectory_events",
            "_token_count",
            "_trajectory_event",
            "_validated_checkpoint",
            "_write_trajectory_events",
            "write_checkpoint_trajectory_projection",
            "write_trajectory_projection",
        ),
        data_tool_events: (
            "_environment_tool_event_payloads",
            "_external_tool_event_payloads",
            "_external_tool_id",
            "_singular_tool_event",
            "_tool_event_payloads",
        ),
    }
    for module, names in expected.items():
        for name in names:
            assert getattr(data_facade, name) is getattr(module, name), name


def test_executor_facade_reexports_split_implementations() -> None:
    expected = {
        executor_state: (
            "WorkflowExecutionError",
            "_ExecutionSlot",
            "_coerce_inputs",
            "_invocation_id",
            "_invocation_metadata",
            "_validate_registry",
            "_validate_unique_input_ids",
        ),
        executor_prompts: (
            "_MAX_JOIN_INPUTS_BYTES",
            "_candidate_result",
            "_candidate_text",
            "_join_inputs_payload",
            "_latest_feedback",
            "_output_text",
            "_render_template",
            "_select_verification_candidate",
        ),
        executor_recovery: (
            "_condition_matches",
            "_source_step_id",
            "_step_execution_identity",
            "_validated_memory_provenance",
        ),
        executor_engine: ("WorkflowExecutor",),
    }
    for module, names in expected.items():
        for name in names:
            assert getattr(executor_facade, name) is getattr(module, name), name


def test_private_data_and_executor_modules_form_acyclic_dags_without_reverse_imports() -> None:
    _assert_acyclic_without_facade_imports(
        _DATA_PRIVATE_MODULES,
        private_prefix=_DATA_PRIVATE_PREFIX,
        facade_module="alphaapollo.workflows.data",
        facade_parent="alphaapollo.workflows",
        facade_leaf="data",
    )
    _assert_acyclic_without_facade_imports(
        _EXECUTOR_PRIVATE_MODULES,
        private_prefix=_EXECUTOR_PRIVATE_PREFIX,
        facade_module="alphaapollo.workflows.executor",
        facade_parent="alphaapollo.workflows",
        facade_leaf="executor",
    )


@pytest.mark.parametrize(
    ("facade_path", "private_modules"),
    [
        (_DATA_FACADE, _DATA_PRIVATE_MODULES),
        (_EXECUTOR_FACADE, _EXECUTOR_PRIVATE_MODULES),
    ],
    ids=["data", "executor"],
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


@pytest.mark.parametrize(
    "module",
    [scoring_module, training_export_module],
    ids=["scoring", "training_export"],
)
def test_decomposed_workflow_and_export_functions_stay_bounded(module: ModuleType) -> None:
    path = Path(module.__file__)
    oversized = [
        f"{name} ({length} lines)" for name, length in _function_line_lengths(path) if length >= 120
    ]
    assert oversized == [], f"{module.__name__} has oversized functions: {oversized}"


def test_importing_data_and_executor_preserves_lazy_dependencies() -> None:
    probe = (
        "import sys\n"
        "import alphaapollo.workflows.data as wf_data\n"
        "assert 'alphadiana' not in sys.modules\n"
        "assert 'pyarrow' not in sys.modules\n"
        "import alphaapollo.workflows.executor as wf_exec\n"
        "assert 'alphaapollo.workflows.parallel' not in sys.modules\n"
        "assert 'alphaapollo.workflows.memory' not in sys.modules\n"
        "assert wf_data.Cell is not None\n"
        "assert wf_exec.WorkflowExecutor is not None\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
