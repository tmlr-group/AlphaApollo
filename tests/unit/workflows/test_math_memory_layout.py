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

"""Compatibility, layout, and bound tests for the math memory facade."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from alphaapollo.domains.math import search as math_search
from alphaapollo.reasoning.search import population as search_population
from alphaapollo.workflows.memory import math as math_facade
from alphaapollo.workflows.memory._math import (
    adapter,
    evidence,
    journal,
    lifecycle,
    paradigms,
    restore,
    seeding,
    session,
    settings,
    verify,
)

_FACADE = Path(math_facade.__file__)
_PRIVATE_PREFIX = "alphaapollo.workflows.memory._math."
_PRIVATE_MODULES = (
    settings,
    evidence,
    adapter,
    journal,
    verify,
    restore,
    seeding,
    paradigms,
    lifecycle,
    session,
)


def _function_line_lengths(path: Path) -> list[tuple[str, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    lengths: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assert node.end_lineno is not None
            lengths.append((node.name, node.end_lineno - node.lineno + 1))
    return lengths


def test_math_facade_contains_only_reexports() -> None:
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
    assert set(exported) <= set(imported)


def test_math_facade_reexports_split_implementations() -> None:
    assert math_facade.SKYDISCOVER_COMMIT == search_population.SKYDISCOVER_COMMIT
    assert (
        math_facade.SKYDISCOVER_MAX_SOLUTION_LENGTH
        == search_population.SKYDISCOVER_MAX_SOLUTION_LENGTH
    )
    assert math_facade._CIRCLE_PACKING_SYSTEM_PROMPT is math_search.CIRCLE_PACKING_SYSTEM_PROMPT
    assert math_facade._load_skydiscover_prompt_builder is math_search.circle_packing_prompt_builder
    assert math_facade._load_skydiscover_database is search_population._load_skydiscover_database
    assert (
        math_facade._load_ada_paradigm_generator is search_population._load_ada_paradigm_generator
    )
    assert (
        math_facade._validated_skydiscover_database_config
        is search_population._validated_skydiscover_database_config
    )
    expected = {
        settings: (
            "_CIRCLE_PACKING_SYSTEM_PROMPT",
            "_MathMemorySettings",
            "_SearchState",
            "_load_skydiscover_prompt_builder",
            "_validated_math_memory_settings",
            "_validated_options",
            "math_search_name",
            "validate_math_memory_composition",
        ),
        evidence: (
            "_candidate_changes_summary",
            "_candidate_evidence",
            "_canonical_candidate_result",
            "_observation_text",
            "_raw_model_response",
            "_scalar_metadata",
            "_solution_text",
        ),
        adapter: ("MathMemoryAdapter",),
        verify: (
            "_restore_best_of_n_state",
            "_validate_recovered_program",
        ),
        session: ("MathMemorySession",),
    }
    for module, names in expected.items():
        for name in names:
            assert getattr(math_facade, name) is getattr(module, name), name


def test_private_math_modules_form_acyclic_dag_without_reverse_imports() -> None:
    graph: dict[str, set[str]] = {}
    for module in _PRIVATE_MODULES:
        short = module.__name__.removeprefix(_PRIVATE_PREFIX)
        deps: set[str] = set()
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "alphaapollo.workflows.memory.math", (
                    f"{module.__name__} reverse-imports alphaapollo.workflows.memory.math"
                )
                assert not (
                    mod == "alphaapollo.workflows.memory"
                    and any(alias.name == "math" for alias in node.names)
                ), f"{module.__name__} reverse-imports alphaapollo.workflows.memory.math"
                if mod.startswith(_PRIVATE_PREFIX):
                    deps.add(mod.removeprefix(_PRIVATE_PREFIX))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "alphaapollo.workflows.memory.math", (
                        f"{module.__name__} reverse-imports alphaapollo.workflows.memory.math"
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


def test_math_facade_private_modules_and_functions_stay_bounded() -> None:
    facade_lines = len(_FACADE.read_text(encoding="utf-8").splitlines())
    assert facade_lines < 200, f"math facade grew to {facade_lines} lines"
    for module in _PRIVATE_MODULES:
        path = Path(module.__file__)
        lines = len(path.read_text(encoding="utf-8").splitlines())
        assert lines < 500, f"{module.__name__} grew to {lines} lines"
        oversized = [
            f"{name} ({length} lines)"
            for name, length in _function_line_lengths(path)
            if length >= 120
        ]
        assert oversized == [], f"{module.__name__} has oversized functions: {oversized}"


def test_importing_math_memory_does_not_eagerly_import_skydiscover() -> None:
    probe = (
        "import sys\n"
        "import alphaapollo.workflows.memory.math as mm\n"
        "assert 'skydiscover' not in sys.modules\n"
        "assert mm.math_search_name('math_topk') == 'topk'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
