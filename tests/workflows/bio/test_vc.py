from __future__ import annotations

import subprocess
from pathlib import Path

import anndata
import numpy as np
import pandas as pd

from alphaapollo.workflows.bio import fake_predict, make_task, released_predict
from alphaapollo.workflows.bio.vc import mean_expression, state_predict
from tests.workflows.bio.conftest import GENES


def test_mean_expression_matches_a_hand_computed_mean(gene_adata: Path):
    adata = anndata.read_h5ad(gene_adata)
    expected = adata[adata.obs["gene"] == "MYC"].X.mean(axis=0)

    assert np.allclose(mean_expression(gene_adata, "gene", "MYC"), expected)


def test_fake_predict_is_deterministic(gene_adata: Path, tmp_path: Path):
    task = make_task("gene", gene_adata, tmp_path)

    first = fake_predict(task, "MYC", tmp_path)
    second = fake_predict(task, "MYC", tmp_path)

    assert np.array_equal(first.values, second.values)
    assert not np.array_equal(first.values, fake_predict(task, "TP53", tmp_path).values)


def test_fake_predict_writes_its_vector(gene_adata: Path, tmp_path: Path):
    task = make_task("gene", gene_adata, tmp_path)

    prediction = fake_predict(task, "MYC", tmp_path)

    assert prediction.meta["backend"] == "fake"
    assert np.array_equal(np.load(prediction.meta["path"]), prediction.values)
    assert prediction.values.shape == (len(GENES),)


def test_state_predict_assembles_argv_and_reads_the_output(gene_adata, tmp_path, monkeypatch):
    task = make_task("gene", gene_adata, tmp_path / "model")
    seen = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        output = Path(argv[argv.index("--output") + 1])
        anndata.AnnData(
            X=np.ones((3, len(GENES)), dtype=np.float32),
            obs=pd.DataFrame({"gene": ["MYC"] * 3}, index=list("abc")),
            var=pd.DataFrame(index=GENES),
        ).write_h5ad(output)
        return subprocess.CompletedProcess(argv, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    prediction = state_predict(task, "MYC", tmp_path)

    assert seen["argv"][:3] == ["state", "tx", "infer"]
    assert seen["argv"][seen["argv"].index("--pert-col") + 1] == "gene"
    assert seen["argv"][seen["argv"].index("--model-dir") + 1] == str(tmp_path / "model")
    # The CLI defaults --checkpoint to final.ckpt; the pinned, hash-verified one is best.
    assert seen["argv"][seen["argv"].index("--checkpoint") + 1].endswith("checkpoints/best.ckpt")
    assert seen["argv"][seen["argv"].index("--control-pert") + 1] == "non-targeting"
    assert seen["argv"][seen["argv"].index("--output") + 1].endswith(".h5ad")
    assert seen["argv"][seen["argv"].index("--adata") + 1] == str(gene_adata)
    assert prediction.meta["exit_code"] == 0
    assert np.array_equal(prediction.values, np.ones(len(GENES)))


def test_released_predict_reads_the_paired_prediction_file(released_pair: Path, tmp_path: Path):
    task = make_task("gene", released_pair, tmp_path)

    prediction = released_predict(task, "MYC", tmp_path)

    assert prediction.meta["backend"] == "released"
    assert prediction.meta["path"].endswith("k562_pred_mini.h5ad")
    assert np.allclose(
        prediction.values,
        mean_expression(released_pair.with_name("k562_pred_mini.h5ad"), "gene", "MYC"),
    )


def test_released_predict_differs_from_the_real_profile(released_pair: Path, tmp_path: Path):
    """A lookup that silently returned the real data would score a perfect 1.0 forever."""
    task = make_task("gene", released_pair, tmp_path)

    prediction = released_predict(task, "MYC", tmp_path)

    assert not np.allclose(prediction.values, mean_expression(released_pair, "gene", "MYC"))
