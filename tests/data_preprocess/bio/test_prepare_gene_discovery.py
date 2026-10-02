"""Gene Discovery input preparation contracts."""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.data_preprocess.bio import GeneDiscoveryInputs

prepare_module = importlib.import_module("alphaapollo.data_preprocess.bio.prepare_gene_discovery")


@pytest.mark.parametrize("scope", ["model_test", "all_supported"])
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
    scope: str,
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
    ad.AnnData(
        X=np.zeros((2, 2)),
        obs={"gene": ["A", "non-targeting"], "cell_line": ["k562"] * 2},
        var=pd.DataFrame(index=["G1", "G2"]),
    ).write_h5ad(evaluation_dir / "adata_pred.h5ad")
    ad.AnnData(
        X=np.zeros((8, 2)),
        var=pd.DataFrame(index=["G1", "G2"]),
        obs={
            "gene": ["non-targeting"] * 8,
            "cell_line": ["k562"] * 8,
            "gem_group": ["1"] * 8,
        },
    ).write_h5ad(evaluation_dir / "adata_real.h5ad")
    parquet = tmp_path / "replogle_k562_essential_full-h.all-all.pq"
    pd.DataFrame(
        {
            "pert": ["A", "B", "C", "D"],
            "pheno": [phenotype] * 4,
            "mean_diff": [0.1, 1.0, 0.0, 0.0],
            split_column: ["val"] * 4,
        }
    ).to_parquet(parquet)
    binding = SimpleNamespace(
        checkpoint_sha256=checkpoint_sha256,
        seed=7,
        model_spec_digest="m" * 64,
        model_spec=SimpleNamespace(
            cell_context="k562",
            gene_axis_digest="g" * 64,
            model_dump=lambda **_: {
                "cell_context": "k562",
                "checkpoint_sha256": checkpoint_sha256,
                "public_mapping_digest": "p" * 64,
                "gene_axis_digest": "g" * 64,
            },
        ),
    )
    monkeypatch.setattr(prepare_module, "load_state_model_binding", lambda _: binding)
    mapping = SimpleNamespace(
        perturbation_axis=("A", "B", "C", "D", "non-targeting"),
        gene_axis=("G1", "G2"),
        digest="p" * 64,
        source=SimpleNamespace(model_dump=lambda **_: {"revision": "test"}),
        split_membership={"k562": SimpleNamespace(train=("C",), validation=(), test=("A", "B"))},
    )
    monkeypatch.setattr(prepare_module, "load_state_public_mapping", lambda _: mapping)
    from alphaapollo.data_preprocess.bio import expression_identity

    monkeypatch.setattr(expression_identity, "load_state_public_mapping", lambda _: mapping)
    evidence = tmp_path / "evidence.txt"
    evidence.write_text("Synthetic named-axis fixture; no numerical transform.")
    expression_identity.write_expression_manifest(
        model_dir,
        binding,
        expression_space=expression_identity.EXPRESSION_SPACE,
        source_evidence=evidence,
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
            candidate_scope=scope,
        ),
        reuse_state_output=False,
    )

    expected = ("A", "B") if scope == "model_test" else ("A", "B", "C", "D")
    assert prepared.candidates == expected
    assert prepared.labels == {gene: gene == "B" for gene in expected}
    assert {
        row["candidate_id"]: row["model_split"] for row in prepared.candidate_audit["rows"]
    } == {"A": "test", "B": "test", "C": "train", "D": "unlisted"}
    basal = ad.read_h5ad(prepared.basal_path)
    assert basal.uns["apollo_expression"]["checkpoint_sha256"] == checkpoint_sha256
    # A swapped numerical space or mutated release must fail before a new run.
    import json

    manifest_path = model_dir / expression_identity.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text())
    manifest["expression_space"] = "unknown"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="expression_space mismatch"):
        expression_identity.load_expression_manifest(model_dir, binding, control="non-targeting")
    manifest["expression_space"] = expression_identity.EXPRESSION_SPACE
    manifest_path.write_text(json.dumps(manifest))
    with (evaluation_dir / "adata_pred.h5ad").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="digest/shape mismatch"):
        expression_identity.load_expression_manifest(model_dir, binding, control="non-targeting")

    assert prepared.seed == 7
    assert prepared.phenotype == phenotype
    assert prepared.split_column == split_column


def test_evidence_loader_preserves_non_default_seed(tmp_path, monkeypatch):
    import json
    from dataclasses import asdict

    from alphaapollo.common.execution.bio.state_inference import (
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
