"""Issue-252-aligned package ownership tests for Apollo-Bio."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from alphaapollo.common.execution.bio import CandidateKey as ExecutionCandidateKey
from alphaapollo.data_preprocess.bio import CandidateKey as PreparationCandidateKey
from alphaapollo.data_preprocess.bio import prepare_gene_discovery_inputs
from examples.bio.ui.run_view import build_view, find_runs

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_CURRENT_LAYOUT = {
    "alphaapollo/common/environment/bio/__init__.py",
    "alphaapollo/common/environment/bio/environment.py",
    "alphaapollo/common/execution/bio/__init__.py",
    "alphaapollo/common/execution/bio/evolution.py",
    "alphaapollo/common/execution/bio/schemas.py",
    "alphaapollo/common/execution/bio/state.py",
    "alphaapollo/common/execution/bio/strategy_evaluation.py",
    "alphaapollo/common/execution/bio/evaluation/__init__.py",
    "alphaapollo/common/execution/bio/evaluation/bundle.py",
    "alphaapollo/common/execution/bio/evaluation/ledger.py",
    "alphaapollo/common/execution/bio/evaluation/metrics.py",
    "alphaapollo/common/execution/bio/evaluation/models.py",
    "alphaapollo/common/execution/bio/evaluation/sandbox.py",
    "alphaapollo/common/execution/bio/evaluation/validator.py",
    "alphaapollo/common/execution/tools/bio/__init__.py",
    "alphaapollo/common/execution/tools/bio/mcp.py",
    "alphaapollo/common/execution/tools/bio/scientific.py",
    "alphaapollo/data_preprocess/bio/__init__.py",
    "alphaapollo/data_preprocess/bio/prepare_gene_discovery.py",
    "alphaapollo/data_preprocess/bio/task_package.py",
    "examples/bio/agent.py",
    "examples/bio/gene_discovery.py",
    "examples/bio/ui/app.py",
    "examples/bio/ui/components.py",
    "examples/bio/ui/discovery_view.py",
    "examples/bio/ui/run_view.py",
    "examples/bio/ui/state.py",
    "examples/bio/run_gene_discovery.py",
    "examples/bio/run_ui.py",
}
_LEGACY_PATHS = {
    "alphaapollo/workflows/bio/agent_runtime.py",
    "alphaapollo/workflows/bio/evaluation",
    "alphaapollo/workflows/bio/evolve.py",
    "alphaapollo/workflows/bio/external_bridge.py",
    "alphaapollo/workflows/bio/gene_demo.py",
    "alphaapollo/workflows/bio/scientific_tools.py",
    "alphaapollo/workflows/bio/state_evolve_client.py",
    "alphaapollo/workflows/bio/task_package.py",
    "alphaapollo/workflows/bio/agent.py",
    "alphaapollo/workflows/bio/evolution.py",
    "alphaapollo/workflows/bio/gene_discovery.py",
    "alphaapollo/workflows/bio/strategy_evaluation.py",
    "alphaapollo/workflows/bio/tool_bridge.py",
    "scripts/run_bio_gene_demo.py",
    "scripts/run_bio_ui.py",
}


def test_current_layout_has_one_owner_per_bio_capability() -> None:
    missing = sorted(path for path in _CURRENT_LAYOUT if not (_REPOSITORY_ROOT / path).is_file())
    retained_legacy = sorted(path for path in _LEGACY_PATHS if (_REPOSITORY_ROOT / path).exists())

    assert missing == []
    assert retained_legacy == []


def test_preparation_and_evaluation_share_one_candidate_key_schema() -> None:
    assert PreparationCandidateKey is ExecutionCandidateKey


def test_preparation_does_not_start_state_inference() -> None:
    source = inspect.getsource(prepare_gene_discovery_inputs)

    assert "subprocess" not in source
    assert "run_state_inference" not in source


def test_run_discovery_ignores_unrelated_json_files(tmp_path) -> None:
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "result.json").write_text("{}")

    assert find_runs(tmp_path) == []


def test_run_view_refuses_a_directory_without_a_manifest(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="no supported Apollo-Bio manifest"):
        build_view(tmp_path)
