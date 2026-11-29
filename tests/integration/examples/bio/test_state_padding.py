"""Verify the packaged padding optimization against the native row-insertion semantics."""

import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse


def packaged_padding(monkeypatch):
    source = (
        Path(__file__).resolve().parents[4]
        / "examples/bio/arc_state_patch/state/_cli/_tx/_infer.py"
    )
    module = ast.parse(source.read_text())
    infer = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_tx_infer"
    )
    padding = next(
        node
        for node in infer.body
        if isinstance(node, ast.FunctionDef) and node.name == "pad_adata_with_tsv"
    )
    isolated = ast.Module(body=[padding], type_ignores=[])
    namespace = {"np": np, "pd": pd, "os": os}
    monkeypatch.setitem(sys.modules, "scanpy", SimpleNamespace(AnnData=ad.AnnData))
    exec(compile(isolated, str(source), "exec"), namespace)
    return namespace[padding.name]


def test_padding_read_failure_preserves_its_original_cause(tmp_path, monkeypatch):
    basal = ad.AnnData(
        X=np.ones((1, 1), dtype=np.float32),
        obs=pd.DataFrame({"gene": ["non-targeting"]}, index=["control"]),
    )
    tsv = tmp_path / "empty.tsv"
    tsv.write_bytes(b"")
    with pytest.raises(ValueError, match="Error reading TSV file") as error:
        packaged_padding(monkeypatch)(
            basal, str(tsv), "gene", "non-targeting", np.random.RandomState(42), True
        )
    assert isinstance(error.value.__cause__, pd.errors.EmptyDataError)


@pytest.mark.parametrize("sparse_x", [False, True])
@pytest.mark.parametrize("seed", [42, 43])
def test_vectorized_padding_preserves_native_rng_rows_and_metadata(
    tmp_path, monkeypatch, sparse_x, seed
):
    basal = ad.AnnData(
        X=np.arange(64 * 4, dtype=np.float32).reshape(64, 4),
        obs=pd.DataFrame(
            {
                "gene": pd.Categorical(["non-targeting"] * 64),
                "cell_line": pd.Categorical(["k562"] * 64),
                "gem_group": pd.Categorical([str(i % 3) for i in range(64)]),
            },
            index=[str(i) for i in range(64)],
        ),
    )
    if sparse_x:
        basal.X = sparse.csr_matrix(basal.X)
    basal.obsm["embedded"] = np.arange(64 * 2).reshape(64, 2)
    basal.uns["frozen"] = "metadata"
    tsv = tmp_path / "candidates.tsv"
    names = [f"G{i}" for i in range(100)]
    pd.DataFrame({"perturbation": names, "num_cells": 8}).to_csv(tsv, sep="\t", index=False)
    rng = np.random.RandomState(seed)
    positions, labels = [], []
    for name in names:
        positions.extend(rng.choice(np.arange(64), size=8, replace=True))
        labels.extend([name] * 8)
    native_obs = basal.obs.copy()
    for index, (position, label) in enumerate(zip(positions, labels, strict=True)):
        row = basal.obs.iloc[position].copy()
        row["gene"] = label
        native_obs.loc[64 + index] = row
    dense = basal.X.toarray() if sparse_x else basal.X
    actual = packaged_padding(monkeypatch)(
        basal, str(tsv), "gene", "non-targeting", np.random.RandomState(seed), True
    )
    assert actual.shape == (864, 4)
    np.testing.assert_array_equal(actual.X, np.vstack([dense, dense[positions]]))
    np.testing.assert_array_equal(
        actual.obsm["embedded"],
        np.vstack([basal.obsm["embedded"], basal.obsm["embedded"][positions]]),
    )
    assert actual.obs_names.tolist() == [str(value) for value in native_obs.index]
    for column in native_obs:
        assert actual.obs[column].astype(str).tolist() == native_obs[column].astype(str).tolist()
    assert actual.uns == basal.uns
