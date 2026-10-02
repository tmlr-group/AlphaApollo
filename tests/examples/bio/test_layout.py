"""Issue-252-aligned package ownership tests for Apollo-Bio."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from alphaapollo.common.execution import bio as execution_bio
from alphaapollo.data_preprocess.bio import CandidateKey as PreparationCandidateKey
from alphaapollo.data_preprocess.bio import prepare_gene_discovery_inputs
from demo.adapters.bio import build_view, find_runs
from demo.ui.app import serve as shared_demo_serve
from examples.bio.run_ui import serve as compatibility_serve

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_CURRENT_LAYOUT = {
    "alphaapollo/common/environment/bio/__init__.py",
    "alphaapollo/common/environment/bio/environment.py",
    "alphaapollo/common/execution/bio/__init__.py",
    "alphaapollo/common/execution/bio/evolution.py",
    "alphaapollo/common/execution/bio/schemas.py",
    "alphaapollo/common/execution/bio/state_inference.py",
    "alphaapollo/common/execution/bio/state_binding.py",
    "alphaapollo/common/execution/bio/strategy_evaluation.py",
    "alphaapollo/common/execution/bio/vc_baseline.py",
    "alphaapollo/common/grader/bio/__init__.py",
    "alphaapollo/common/grader/bio/bundle.py",
    "alphaapollo/common/grader/bio/config.py",
    "alphaapollo/common/grader/bio/image_entrypoint.py",
    "alphaapollo/common/grader/bio/ledger.py",
    "alphaapollo/common/grader/bio/metrics.py",
    "alphaapollo/common/grader/bio/models.py",
    "alphaapollo/common/grader/bio/sandbox.py",
    "alphaapollo/common/grader/bio/validator.py",
    "alphaapollo/configs/grader/bio_perturb_hd.yaml",
    "alphaapollo/configs/bio/gene_discovery.yaml",
    "alphaapollo/configs/bio/drug_discovery.yaml",
    "alphaapollo/common/execution/tools/bio/__init__.py",
    "alphaapollo/common/execution/tools/bio/analysis.py",
    "alphaapollo/common/execution/tools/bio/analysis_operation.py",
    "alphaapollo/common/execution/tools/bio/analysis_sandbox.py",
    "alphaapollo/common/execution/tools/bio/chemistry.py",
    "alphaapollo/common/execution/tools/bio/chemistry_operation.py",
    "alphaapollo/common/execution/tools/bio/chemistry_sandbox.py",
    "alphaapollo/common/execution/tools/bio/mcp.py",
    "alphaapollo/common/execution/tools/bio/container_entrypoint.py",
    "alphaapollo/common/execution/tools/bio/evidence.py",
    "alphaapollo/common/execution/tools/bio/response_matrix_inspection.py",
    "alphaapollo/common/execution/tools/bio/sandbox.py",
    "alphaapollo/common/execution/tools/bio/tool_executor.py",
    "alphaapollo/common/execution/tools/bio/retrieval.py",
    "alphaapollo/common/execution/tools/bio/retrieval_operation.py",
    "alphaapollo/common/execution/tools/bio/retrieval_sandbox.py",
    "alphaapollo/common/execution/tools/bio/state_operation.py",
    "alphaapollo/common/execution/tools/bio/state_image_identity.py",
    "alphaapollo/common/execution/tools/bio/vc.py",
    "alphaapollo/data_preprocess/bio/__init__.py",
    "alphaapollo/data_preprocess/bio/build_evidence_snapshot.py",
    "alphaapollo/data_preprocess/bio/prepare_gene_discovery.py",
    "alphaapollo/data_preprocess/bio/prepare_drug_perturbation.py",
    "alphaapollo/data_preprocess/bio/perturbhd/__init__.py",
    "alphaapollo/data_preprocess/bio/perturbhd/__main__.py",
    "alphaapollo/data_preprocess/bio/perturbhd/cli.py",
    "alphaapollo/data_preprocess/bio/perturbhd/conformance.py",
    "alphaapollo/data_preprocess/bio/perturbhd/contracts.py",
    "alphaapollo/data_preprocess/bio/perturbhd/dataloader.py",
    "alphaapollo/data_preprocess/bio/perturbhd/evaluator.py",
    "alphaapollo/data_preprocess/bio/perturbhd/evaluator_image.py",
    "alphaapollo/data_preprocess/bio/perturbhd/freeze.py",
    "alphaapollo/data_preprocess/bio/perturbhd/reconstruction.py",
    "alphaapollo/data_preprocess/bio/perturbhd/source_and_splits.py",
    "alphaapollo/data_preprocess/bio/perturbhd/source_registry_v1.json",
    "alphaapollo/data_preprocess/bio/task_package.py",
    "examples/bio/agent.py",
    "examples/bio/config.py",
    "examples/bio/Containerfile.vc",
    "examples/bio/Containerfile.chemistry",
    "examples/bio/build_vc_image.sh",
    "examples/bio/Containerfile.retrieval",
    "examples/bio/build_chemistry_image.sh",
    "examples/bio/build_retrieval_image.sh",
    "examples/bio/gene_discovery.py",
    # Stable facades delegate execution, rendering, and acquisition to these owners.
    "examples/bio/_gene_discovery/run.py",
    "examples/bio/_gene_discovery/report.py",
    "examples/bio/_gene_discovery/preparation.py",
    "alphaapollo/common/execution/bio/target_scoring.py",
    "alphaapollo/common/grader/bio/ranking_evaluator.py",
    "alphaapollo/common/execution/bio/inference_budget.py",
    "alphaapollo/common/execution/tools/bio/budgeted_state_predictor.py",
    "examples/bio/_vcc2025/preflight.py",
    "examples/bio/_vcc2025/acquisition.py",
    "examples/bio/_vcc2025/cli.py",
    "examples/bio/drug_evolution.py",
    "examples/bio/drug_perturbation_smoke.py",
    "examples/bio/render_drug_gpu_run.py",
    "examples/bio/run_tahoe_gpu_smoke.py",
    "examples/bio/vc_baseline.py",
    "demo/adapters/bio.py",
    "demo/adapters/bio_discovery.py",
    "demo/adapters/bio_drug.py",
    "demo/ui/app.py",
    "demo/ui/components.py",
    "demo/ui/state.py",
    "demo/ui/static/bio_evolution.css",
    "demo/ui/static/bio_replay.js",
    "examples/bio/run_gene_discovery.py",
    "examples/bio/response_matrix_sandbox_smoke.py",
    "examples/bio/analysis_sandbox_smoke.py",
    "examples/bio/state_sandbox_smoke.py",
    "examples/bio/run_ui.py",
    "examples/bio/run_vc_baseline.py",
    "examples/bio/README.md",
}
_LEGACY_PATHS = {
    # Budget and prediction have shared owners; do not restore private copies.
    "examples/bio/_adaptive_vc/budget.py",
    "examples/bio/_adaptive_vc/predictor.py",
    "examples/bio/ui",
    "examples/bio/Containerfile.state",
    "examples/bio/Containerfile.tools",
    "examples/bio/build_state_image.sh",
    "examples/bio/build_tool_image.sh",
    "alphaapollo/common/execution/bio/evaluation",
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


def test_bio_ui_launcher_delegates_to_shared_demo() -> None:
    assert compatibility_serve is shared_demo_serve


def test_preparation_and_evaluation_share_one_candidate_key_schema() -> None:
    assert PreparationCandidateKey is execution_bio.CandidateKey


def test_preparation_does_not_start_state_inference() -> None:
    source = inspect.getsource(prepare_gene_discovery_inputs)

    assert "subprocess" not in source
    assert "run_state_inference" not in source


def test_vc_image_builder_uses_one_reviewed_binding_authority() -> None:
    source = (_REPOSITORY_ROOT / "examples/bio/build_vc_image.sh").read_text()

    assert "STATE_BINDING:?set STATE_BINDING" in source
    assert "prepare_state_model_image.py" in source
    assert "STATE_CHECKPOINT_SHA256:?" not in source
    assert "STATE_RELEASE:?" not in source


def test_vc_image_is_the_only_state_and_analysis_runtime() -> None:
    containerfile = (_REPOSITORY_ROOT / "examples/bio/Containerfile.vc").read_text()

    assert "COPY runtime/ /opt/arc-state/" in containerfile
    assert "COPY model/ /models/state-model/" in containerfile
    assert "COPY bio_tool/ /opt/alphaapollo-bio/" in containerfile
    assert "state_image_identity.py" in containerfile
    assert "container_entrypoint.py" in containerfile


def test_run_discovery_ignores_unrelated_json_files(tmp_path) -> None:
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "result.json").write_text("{}")

    assert find_runs(tmp_path) == []


def test_run_view_refuses_a_directory_without_a_manifest(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="no supported Apollo-Bio manifest"):
        build_view(tmp_path)


@pytest.mark.parametrize(
    "facade, owner, names",
    [
        (
            "alphaapollo.common.execution.bio.state_model",
            "alphaapollo.common.execution.bio.state_binding",
            (
                "StateModelSpec",
                "StateModelBinding",
                "load_state_model_binding",
                "load_state_public_mapping",
            ),
        ),
        (
            "alphaapollo.common.execution.bio.state",
            "alphaapollo.common.execution.bio.state_inference",
            ("StateInferenceReceipt", "run_state_inference", "run_state_sandbox_inference"),
        ),
        (
            "alphaapollo.common.execution.tools.bio.scientific",
            "alphaapollo.common.execution.tools.bio.tool_executor",
            (
                "BioScientificToolExecutor",
                "BIO_TOOL_SPECS",
                "bio_tool_catalog",
                "StateBudgetExceeded",
                "BioSandboxReceipt",
                "BioToolSandbox",
            ),
        ),
        (
            "alphaapollo.common.execution.tools.bio.response_matrix",
            "alphaapollo.common.execution.tools.bio.response_matrix_inspection",
            ("ResponseMatrixInspectResult", "inspect_matrix", "create_response_matrix_sandbox"),
        ),
        (
            "alphaapollo.common.execution.tools.bio.adaptive_vc",
            "alphaapollo.common.execution.tools.bio.budgeted_state_predictor",
            ("AdaptiveVCPredictor", "BudgetedStatePredictor"),
        ),
        (
            "examples.bio.gene_discovery",
            "examples.bio._gene_discovery.run",
            (
                "run_gene_discovery",
                "run_gene_discovery_config",
                "SandboxedRankingClient",
                "build_evaluator_image",
                "create_state_only_executor",
                "write_state_bridge_config",
            ),
        ),
        (
            "examples.bio.gene_discovery",
            "examples.bio._gene_discovery.report",
            ("hydrate_demo_evidence",),
        ),
        (
            "examples.bio.adaptive_vc",
            "alphaapollo.common.execution.bio.inference_budget",
            ("AdaptiveVCBudget", "AdaptiveVCBudgetLedger"),
        ),
        (
            "examples.bio.adaptive_vc",
            "alphaapollo.common.execution.tools.bio.budgeted_state_predictor",
            ("AdaptiveVCPredictor",),
        ),
        (
            "alphaapollo.data_preprocess.bio.target_scoring",
            "alphaapollo.common.execution.bio.target_scoring",
            ("TargetScoringConfig", "fit_train_mapping", "freeze_mapping", "score_matrix"),
        ),
        (
            "examples.bio.gene_discovery",
            "alphaapollo.common.grader.bio.ranking_evaluator",
            ("SandboxedRankingClient",),
        ),
        (
            "examples.bio.tool_bundle_smoke",
            "examples.bio.tool_bundle_inputs",
            ("check_config",),
        ),
        (
            "examples.bio.vcc2025_frozen_vc_analog",
            "examples.bio._vcc2025.preflight",
            ("run_preflight", "PreflightConfig", "OfficialObject"),
        ),
        (
            "examples.bio.vcc2025_frozen_vc_analog",
            "examples.bio._vcc2025.acquisition",
            ("acquire_vcc_assets", "acquire_vcc_assets_https"),
        ),
        (
            "examples.bio.tool_config",
            "alphaapollo.common.execution.bio.target_scoring",
            ("TargetScoringConfig",),
        ),
    ],
)
def test_public_bio_facades_preserve_object_identity(facade, owner, names):
    from importlib import import_module

    public, implementation = import_module(facade), import_module(owner)
    for name in names:
        assert getattr(public, name) is getattr(implementation, name)


def test_legacy_predictor_name_is_the_budgeted_state_predictor():
    from alphaapollo.common.execution.tools.bio.budgeted_state_predictor import (
        BudgetedStatePredictor,
    )
    from examples.bio.adaptive_vc import AdaptiveVCPredictor

    assert AdaptiveVCPredictor is BudgetedStatePredictor


@pytest.mark.parametrize(
    "module_name",
    [
        "alphaapollo.common.execution.bio.inference_budget",
        "alphaapollo.common.execution.bio.target_scoring",
        "alphaapollo.common.execution.tools.bio.budgeted_state_predictor",
        "alphaapollo.common.grader.bio.ranking_evaluator",
    ],
)
def test_shared_bio_owners_do_not_import_application_layers(module_name):
    import ast
    from importlib import import_module

    source = inspect.getsource(import_module(module_name))
    forbidden = ("examples", "demo", "alphaapollo.workflows", "alphaapollo.data_preprocess")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        elif isinstance(node, ast.Import):
            names = [item.name for item in node.names]
        else:
            continue
        assert not any(name.startswith(forbidden) for name in names)
