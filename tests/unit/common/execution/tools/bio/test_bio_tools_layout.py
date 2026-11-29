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

"""Compatibility, layout, and bound tests for split Apollo-Bio tool modules."""

from __future__ import annotations

import ast
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from alphaapollo.domains.bio import chemistry as bio_chemistry
from alphaapollo.domains.bio import tools as bio_tools
from alphaapollo.domains.bio.tools import (
    analysis as analysis_facade,
)
from alphaapollo.domains.bio.tools import (
    database_sources,
    evidence,
    functional_sources,
    retrieval,
    sandbox,
)
from alphaapollo.domains.bio.tools import (
    scientific as scientific_facade,
)
from alphaapollo.domains.bio.tools._analysis import (
    differential_expression as analysis_de,
)
from alphaapollo.domains.bio.tools._analysis import (
    matrix as analysis_matrix,
)
from alphaapollo.domains.bio.tools._analysis import (
    pathway as analysis_pathway,
)
from alphaapollo.domains.bio.tools._analysis import (
    qc as analysis_qc,
)
from alphaapollo.domains.bio.tools._analysis import (
    schemas as analysis_schemas,
)
from alphaapollo.domains.bio.tools._scientific import (
    catalog as scientific_catalog,
)
from alphaapollo.domains.bio.tools._scientific import (
    contracts as scientific_contracts,
)
from alphaapollo.domains.bio.tools._scientific import (
    database_projection as scientific_database_projection,
)
from alphaapollo.domains.bio.tools._scientific import (
    executor as scientific_executor,
)
from alphaapollo.domains.bio.tools._scientific import (
    sandbox_handlers as scientific_sandbox_handlers,
)
from alphaapollo.domains.bio.tools._scientific import (
    state_handlers as scientific_state_handlers,
)
from alphaapollo.domains.bio.tools._scientific import (
    validation as scientific_validation,
)

_SCIENTIFIC_FACADE = Path(scientific_facade.__file__)
_SCIENTIFIC_PRIVATE_PREFIX = "alphaapollo.domains.bio.tools._scientific."
_SCIENTIFIC_PRIVATE_MODULES = (
    scientific_contracts,
    scientific_catalog,
    scientific_database_projection,
    scientific_validation,
    scientific_sandbox_handlers,
    scientific_state_handlers,
    scientific_executor,
)

_ANALYSIS_FACADE = Path(analysis_facade.__file__)
_ANALYSIS_PRIVATE_PREFIX = "alphaapollo.domains.bio.tools._analysis."
_ANALYSIS_PRIVATE_MODULES = (
    analysis_schemas,
    analysis_matrix,
    analysis_qc,
    analysis_de,
    analysis_pathway,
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
                if node.level == 1 and mod:
                    deps.add(mod.split(".", 1)[0])
                elif mod.startswith(private_prefix):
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
    ("facade_path", "expected_exports"),
    [
        (
            _SCIENTIFIC_FACADE,
            (
                "AnndataQcInput",
                "ArtifactGetInput",
                "BIO_TOOL_IDS",
                "BIO_TOOL_SOURCE",
                "BIO_TOOL_SPECS",
                "BenchmarkValidateInput",
                "BenchmarkValidator",
                "BioScientificToolExecutor",
                "CORE_BIO_TOOL_IDS",
                "CompoundProfileInput",
                "CompoundSimilarityInput",
                "DifferentialExpressionInput",
                "EffectToHitRankInput",
                "FeatureLookupInput",
                "PREDICTED_CELLS_ARTIFACT_TYPE",
                "PathwayEnrichInput",
                "ResponseAnalyzeInput",
                "ResponseMatrixInspectInput",
                "STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE",
                "StateBudgetExhausted",
                "StatePredictInput",
                "StatePrediction",
                "StatePredictor",
                "bio_tool_catalog",
            ),
        ),
        (
            _ANALYSIS_FACADE,
            (
                "AnndataQcInput",
                "AnndataQcResult",
                "CandidateDisposition",
                "DifferentialExpressionAnalyzer",
                "DifferentialExpressionInput",
                "DifferentialExpressionResult",
                "FeatureCatalog",
                "FeatureLookupInput",
                "FeatureLookupResult",
                "PathwayEnrichInput",
                "PathwayEnrichResult",
                "PathwayEnricher",
                "PathwayEnrichmentProfile",
                "QualityControl",
                "ResponseMatrix",
                "ToolUnavailableError",
            ),
        ),
    ],
    ids=["scientific", "analysis"],
)
def test_bio_tool_facades_contain_only_reexports(
    facade_path: Path, expected_exports: tuple[str, ...]
) -> None:
    tree = ast.parse(facade_path.read_text(encoding="utf-8"))
    other: list[str] = []
    exported: list[str] = []
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.ImportFrom):
            continue
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "__package__"
            and all(isinstance(item, ast.ImportFrom) for item in (*node.body, *node.orelse))
        ):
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
    assert sorted(exported) == sorted(expected_exports)


def test_scientific_facade_reexports_split_implementations() -> None:
    expected = {
        scientific_contracts: (
            "BIO_TOOL_SOURCE",
            "PREDICTED_CELLS_ARTIFACT_TYPE",
            "STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE",
            "ArtifactGetInput",
            "BenchmarkValidateInput",
            "BenchmarkValidator",
            "EffectToHitRankInput",
            "ResponseAnalyzeInput",
            "ResponseMatrixInspectInput",
            "StateBudgetExhausted",
            "StatePredictInput",
            "StatePrediction",
            "StatePredictor",
        ),
        scientific_catalog: (
            "BIO_TOOL_IDS",
            "BIO_TOOL_SPECS",
            "CORE_BIO_TOOL_IDS",
            "bio_tool_catalog",
        ),
        scientific_executor: ("BioScientificToolExecutor",),
        analysis_schemas: (
            "AnndataQcInput",
            "DifferentialExpressionInput",
            "FeatureLookupInput",
            "PathwayEnrichInput",
        ),
        bio_chemistry: ("CompoundProfileInput", "CompoundSimilarityInput"),
        evidence: ("BioSandboxReceipt",),
        retrieval: ("BioRetrieveInput",),
        sandbox: ("BioToolSandbox",),
    }
    for module, names in expected.items():
        for name in names:
            assert getattr(scientific_facade, name) is getattr(module, name), name

    assert bio_tools.BioScientificToolExecutor is scientific_executor.BioScientificToolExecutor
    assert bio_tools.bio_tool_catalog is scientific_catalog.bio_tool_catalog


def test_analysis_facade_reexports_split_implementations() -> None:
    expected = {
        analysis_schemas: (
            "AnndataQcInput",
            "AnndataQcResult",
            "CandidateDisposition",
            "DifferentialExpressionInput",
            "DifferentialExpressionResult",
            "FeatureLookupInput",
            "FeatureLookupResult",
            "PathwayEnrichInput",
            "PathwayEnrichResult",
            "ToolUnavailableError",
        ),
        analysis_matrix: ("ResponseMatrix",),
        analysis_qc: ("FeatureCatalog", "QualityControl"),
        analysis_de: ("DifferentialExpressionAnalyzer",),
        analysis_pathway: ("PathwayEnricher", "PathwayEnrichmentProfile"),
    }
    for module, names in expected.items():
        for name in names:
            assert getattr(analysis_facade, name) is getattr(module, name), name

    assert bio_tools.ResponseMatrix is analysis_matrix.ResponseMatrix
    assert bio_tools.QualityControl is analysis_qc.QualityControl
    assert bio_tools.DifferentialExpressionAnalyzer is analysis_de.DifferentialExpressionAnalyzer
    assert bio_tools.PathwayEnricher is analysis_pathway.PathwayEnricher


def test_private_bio_tool_packages_form_acyclic_dags_without_reverse_imports() -> None:
    _assert_acyclic_without_facade_imports(
        _SCIENTIFIC_PRIVATE_MODULES,
        private_prefix=_SCIENTIFIC_PRIVATE_PREFIX,
        facade_module="alphaapollo.domains.bio.tools.scientific",
        facade_parent="alphaapollo.domains.bio.tools",
        facade_leaf="scientific",
    )
    _assert_acyclic_without_facade_imports(
        _ANALYSIS_PRIVATE_MODULES,
        private_prefix=_ANALYSIS_PRIVATE_PREFIX,
        facade_module="alphaapollo.domains.bio.tools.analysis",
        facade_parent="alphaapollo.domains.bio.tools",
        facade_leaf="analysis",
    )


def test_analysis_private_modules_reach_no_filesystem_or_process() -> None:
    for module in _ANALYSIS_PRIVATE_MODULES:
        source = Path(module.__file__).read_text(encoding="utf-8")
        for forbidden in ("subprocess", "os.environ", "open(", "Path(", "pathlib"):
            assert forbidden not in source, f"{module.__name__} references {forbidden}"


@pytest.mark.parametrize(
    ("facade_path", "private_modules"),
    [
        (_SCIENTIFIC_FACADE, _SCIENTIFIC_PRIVATE_MODULES),
        (_ANALYSIS_FACADE, _ANALYSIS_PRIVATE_MODULES),
    ],
    ids=["scientific", "analysis"],
)
def test_bio_tool_facades_and_private_modules_stay_bounded(
    facade_path: Path, private_modules: tuple[ModuleType, ...]
) -> None:
    facade_lines = len(facade_path.read_text(encoding="utf-8").splitlines())
    assert facade_lines < 150, f"{facade_path.name} facade grew to {facade_lines} lines"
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
    "source_module",
    [database_sources, functional_sources],
    ids=["database_sources", "functional_sources"],
)
def test_retrieval_source_helpers_stay_bounded(source_module: ModuleType) -> None:
    path = Path(source_module.__file__)
    lines = len(path.read_text(encoding="utf-8").splitlines())
    assert lines < 500, f"{source_module.__name__} grew to {lines} lines"
    oversized = [
        f"{name} ({length} lines)" for name, length in _function_line_lengths(path) if length >= 120
    ]
    assert oversized == [], f"{source_module.__name__} has oversized functions: {oversized}"


def test_analysis_loads_standalone_in_container_layout(tmp_path: Path) -> None:
    tools_dir = _ANALYSIS_FACADE.parent
    staged = tmp_path / "bio_tool"
    staged.mkdir()
    shutil.copy2(tools_dir / "analysis.py", staged / "analysis.py")
    shutil.copy2(tools_dir / "analysis_operation.py", staged / "analysis_operation.py")
    shutil.copytree(tools_dir / "_analysis", staged / "_analysis")

    probe = (
        "import sys\n"
        "sys.modules['alphaapollo'] = None\n"
        f"sys.path.insert(0, {str(staged)!r})\n"
        "import analysis\n"
        "import analysis_operation\n"
        "assert hasattr(analysis, 'QualityControl')\n"
        "assert hasattr(analysis_operation, 'anndata_qc')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
