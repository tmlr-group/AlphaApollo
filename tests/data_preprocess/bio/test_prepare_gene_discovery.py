"""Gene Discovery input preparation contracts."""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.data_preprocess.bio import GeneDiscoveryInputs

prepare_module = importlib.import_module("alphaapollo.data_preprocess.bio.prepare_gene_discovery")


@pytest.mark.parametrize(
    "phenotype, split_column",
    [
        (prepare_module.PHENOTYPE, "split-3"),
        ("configured-target", "configured-split"),
    ],
)
def test_candidates_come_from_the_inference_axis_not_released_predictions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phenotype: str,
    split_column: str,
) -> None:
    ad = pytest.importorskip("anndata")
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    model_dir = tmp_path / "model"
    evaluation_dir = model_dir / "eval_best.ckpt"
    checkpoint = model_dir / "checkpoints" / "best.ckpt"
    evaluation_dir.mkdir(parents=True)
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    ad.AnnData(X=np.zeros((1, 2)), obs={"gene": ["A"]}).write_h5ad(
        evaluation_dir / "adata_pred.h5ad"
    )
    ad.AnnData(
        X=np.zeros((8, 2)),
        obs={
            "gene": ["non-targeting"] * 8,
            "cell_line": ["k562"] * 8,
            "gem_group": ["1"] * 8,
        },
    ).write_h5ad(evaluation_dir / "adata_real.h5ad")
    parquet = tmp_path / "replogle_k562_essential_full-h.all-all.pq"
    pd.DataFrame(
        {
            "pert": ["A", "B"],
            "pheno": [phenotype] * 2,
            "mean_diff": [0.1, 1.0],
            split_column: ["val", "val"],
        }
    ).to_parquet(parquet)
    binding = SimpleNamespace(
        checkpoint_sha256=checkpoint_sha256,
        seed=7,
        model_spec=SimpleNamespace(cell_context="k562"),
    )
    monkeypatch.setattr(prepare_module, "load_state_model_binding", lambda _: binding)
    monkeypatch.setattr(
        prepare_module,
        "load_state_public_mapping",
        lambda _: SimpleNamespace(perturbation_axis=("A", "B", "non-targeting")),
    )

    prepared = prepare_module.prepare_gene_discovery_inputs(
        GeneDiscoveryInputs(
            state_model_dir=model_dir,
            state_model_binding=tmp_path / "binding.yaml",
            dataset_id="replogle_k562_essential_full",
            perturbhd_parquet=parquet,
            run_dir=tmp_path / "run",
            cells_per_perturbation=2,
            phenotype=phenotype,
            split_column=split_column,
        ),
        reuse_state_output=False,
    )

    assert prepared.candidates == ("A", "B")
    assert prepared.labels == {"A": False, "B": True}

    assert prepared.seed == 7
    assert prepared.phenotype == phenotype
    assert prepared.split_column == split_column


def test_evidence_loader_preserves_non_default_seed(tmp_path, monkeypatch):
    import json
    from dataclasses import asdict

    from alphaapollo.common.execution.bio.state import (
        StateInferenceReceipt,
        state_inference_receipt_path,
    )

    output = tmp_path / "predicted.h5ad"
    output.write_bytes(b"constructed receipt boundary fixture")
    receipt = StateInferenceReceipt(
        schema_version=1,
        image_reference="local/state@sha256:" + "a" * 64,
        image_digest="sha256:" + "a" * 64,
        checkpoint_sha256="b" * 64,
        basal_sha256="c" * 64,
        candidate_tsv_sha256="d" * 64,
        output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        control_perturbation="non-targeting",
        pert_col="gene",
        celltype_col="cell_line",
        batch_col="gem_group",
        seed=7,
    )
    state_inference_receipt_path(output).write_text(json.dumps(asdict(receipt)))
    prepared = prepare_module.PreparedGeneDiscoveryInputs(
        candidates=("A", "B"),
        labels={"A": True, "B": False},
        checkpoint=tmp_path / "checkpoint",
        checkpoint_sha256="b" * 64,
        released_prediction=tmp_path / "released.h5ad",
        perturbhd_parquet=tmp_path / "missing-benchmark.pq",
        basal_path=tmp_path / "basal.h5ad",
        candidate_tsv=tmp_path / "candidates.tsv",
        state_output=output,
        seed=7,
    )
    # A valid receipt must reach the next boundary, rather than fail against seed 42.
    with pytest.raises(FileNotFoundError, match="missing-benchmark"):
        prepare_module.load_gene_discovery_evidence(prepared)
