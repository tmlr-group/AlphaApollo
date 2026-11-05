"""Issue-252-aligned package ownership tests for Apollo-Bio."""

from __future__ import annotations

import inspect
from importlib.resources import files
from pathlib import Path

import pytest

from alphaapollo.data_preprocess.bio import CandidateKey as PreparationCandidateKey
from alphaapollo.data_preprocess.bio import prepare_gene_discovery_inputs
from alphaapollo.domains.bio import runtime as execution_bio
from examples.basic.replay.adapters.bio import build_view, find_runs
from examples.basic.replay.ui.app import serve as shared_demo_serve
from examples.bio.run_ui import serve as compatibility_serve

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_CURRENT_LAYOUT = {
    "alphaapollo/domains/bio/environment/__init__.py",
    "alphaapollo/domains/bio/environment/environment.py",
    "alphaapollo/domains/bio/runtime/__init__.py",
    "alphaapollo/domains/bio/runtime/evolution.py",
    "alphaapollo/domains/bio/runtime/schemas.py",
    "alphaapollo/domains/bio/runtime/state.py",
    "alphaapollo/domains/bio/runtime/strategy_evaluation.py",
    "alphaapollo/domains/bio/runtime/vc_baseline.py",
    "alphaapollo/integrations/diana/grading/bio/__init__.py",
    "alphaapollo/integrations/diana/grading/bio/bundle.py",
    "alphaapollo/integrations/diana/grading/bio/config.py",
    "alphaapollo/integrations/diana/grading/bio/image_entrypoint.py",
    "alphaapollo/integrations/diana/grading/bio/ledger.py",
    "alphaapollo/integrations/diana/grading/bio/metrics.py",
    "alphaapollo/integrations/diana/grading/bio/models.py",
    "alphaapollo/integrations/diana/grading/bio/sandbox.py",
    "alphaapollo/integrations/diana/grading/bio/validator.py",
    "alphaapollo/configs/grader/bio_perturb_hd.yaml",
    "alphaapollo/configs/bio/gene_discovery.yaml",
    "alphaapollo/configs/bio/drug_discovery.yaml",
    "alphaapollo/domains/bio/tools/__init__.py",
    "alphaapollo/domains/bio/tools/analysis.py",
    "alphaapollo/domains/bio/tools/analysis_operation.py",
    "alphaapollo/domains/bio/tools/analysis_sandbox.py",
    "alphaapollo/domains/bio/tools/chemistry.py",
    "alphaapollo/domains/bio/tools/chemistry_operation.py",
    "alphaapollo/domains/bio/tools/chemistry_sandbox.py",
    "alphaapollo/domains/bio/tools/mcp.py",
    "alphaapollo/domains/bio/tools/container_entrypoint.py",
    "alphaapollo/domains/bio/tools/evidence.py",
    "alphaapollo/domains/bio/tools/response_matrix.py",
    "alphaapollo/domains/bio/tools/sandbox.py",
    "alphaapollo/domains/bio/tools/scientific.py",
    "alphaapollo/domains/bio/tools/retrieval.py",
    "alphaapollo/domains/bio/tools/retrieval_operation.py",
    "alphaapollo/domains/bio/tools/retrieval_sandbox.py",
    "alphaapollo/domains/bio/tools/state_operation.py",
    "alphaapollo/domains/bio/tools/state_image_identity.py",
    "alphaapollo/domains/bio/tools/vc.py",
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
    "examples/bio/build_retrieval_image.sh",
    "examples/bio/build_chemistry_image.sh",
    "examples/bio/gene_discovery.py",
    "examples/bio/drug_evolution.py",
    "examples/bio/drug_perturbation_smoke.py",
    "examples/bio/render_drug_gpu_run.py",
    "examples/bio/run_tahoe_gpu_smoke.py",
    "examples/bio/vc_baseline.py",
    "examples/basic/replay/adapters/bio.py",
    "examples/basic/replay/adapters/bio_discovery.py",
    "examples/basic/replay/adapters/bio_drug.py",
    "examples/basic/replay/ui/app.py",
    "examples/basic/replay/ui/components.py",
    "examples/basic/replay/ui/state.py",
    "examples/bio/run_gene_discovery.py",
    "examples/bio/response_matrix_sandbox_smoke.py",
    "examples/bio/analysis_sandbox_smoke.py",
    "examples/bio/state_sandbox_smoke.py",
    "examples/bio/run_ui.py",
    "examples/bio/run_vc_baseline.py",
    "examples/bio/README.md",
}
_LEGACY_PATHS = {
    "examples/bio/ui",
    "examples/bio/Containerfile.state",
    "examples/bio/Containerfile.tools",
    "examples/bio/build_state_image.sh",
    "examples/bio/build_tool_image.sh",
    "alphaapollo/domains/bio/runtime/evaluation",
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
    for name in ("bio_evolution.css", "bio_replay.js"):
        asset = files("alphacore_gui.replay").joinpath("static", name)
        assert asset.is_file()
        assert asset.read_bytes()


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
    assert '"${runtime_dir}/bin/python"' in source
    assert '"${runtime_python_version}" != "3.12"' in source


def test_vc_image_is_the_only_state_and_analysis_runtime() -> None:
    containerfile = (_REPOSITORY_ROOT / "examples/bio/Containerfile.vc").read_text()

    assert "COPY runtime/ /opt/arc-state/" in containerfile
    assert "COPY model/ /models/state-model/" in containerfile
    assert "COPY bio_tool/ /opt/alphaapollo-bio/" in containerfile
    assert "state_image_identity.py" in containerfile
    assert "container_entrypoint.py" in containerfile
    assert "/opt/arc-state/lib/python3.12/site-packages/state/" in containerfile
    assert "python3.13" not in containerfile


def test_run_discovery_ignores_unrelated_json_files(tmp_path) -> None:
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "result.json").write_text("{}")

    assert find_runs(tmp_path) == []


def test_run_view_refuses_a_directory_without_a_manifest(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="no supported Apollo-Bio manifest"):
        build_view(tmp_path)
