"""The image patch honors named and categorical AnnData row indices."""

from types import SimpleNamespace

import numpy as np
import pytest

from examples.bio.patch_cell_load import patch


@pytest.mark.parametrize("categorical", [False, True])
def test_declared_barcode_index_survives_image_patch(tmp_path, categorical):
    ad = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    h5py = pytest.importorskip("h5py")
    module = tmp_path / "loader.py"
    module.write_text(
        "import numpy as np\nclass Loader:\n"
        "    def _load_cell_barcodes(self):\n"
        '        return self.h5_file["obs/_index"][:]\n'
    )
    patch(module)
    patched = module.read_text()
    patch(module)
    assert module.read_text() == patched
    namespace = {}
    exec(compile(patched, str(module), "exec"), namespace)
    names = (
        pd.CategoricalIndex(["AA", "BB"], name="cell_barcode")
        if categorical
        else pd.Index(["AA", "BB"], name="cell_barcode")
    )
    matrix = ad.AnnData(np.zeros((2, 1)), obs=pd.DataFrame(index=names))
    path = tmp_path / "cells.h5ad"
    matrix.write_h5ad(path)
    with h5py.File(path, "r+") as handle:
        reader = namespace["Loader"]._load_cell_barcodes
        assert reader(SimpleNamespace(h5_file=handle)).tolist() == ["AA", "BB"]
        handle["obs"].attrs["_index"] = "absent"
        with pytest.raises(ValueError, match="index declaration"):
            reader(SimpleNamespace(h5_file=handle))


def test_patch_refuses_unknown_upstream_implementation(tmp_path):
    path = tmp_path / "loader.py"
    path.write_text("class Loader:\n    def _load_cell_barcodes(self):\n        return []\n")
    with pytest.raises(ValueError, match="changed"):
        patch(path)


def test_native_padding_keeps_seeded_samples_and_metadata(tmp_path, monkeypatch):
    import ast
    import os
    import sys
    from pathlib import Path

    ad = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    source = (
        Path(__file__).resolve().parents[3]
        / "examples/bio/arc_state_patch/state/_cli/_tx/_infer.py"
    )
    function = next(
        node
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "pad_adata_with_tsv"
    )
    monkeypatch.setitem(sys.modules, "scanpy", SimpleNamespace(AnnData=ad.AnnData))
    namespace = {"np": np, "pd": pd, "sc": ad, "os": os}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    matrix = ad.AnnData(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        obs=pd.DataFrame(
            {"gene": pd.Categorical(["control", "control"]), "batch": ["batchA", "batchB"]},
            index=["cellA", "cellB"],
        ),
    )
    tsv = tmp_path / "candidates.tsv"
    pd.DataFrame({"perturbation": ["A", "B"], "num_cells": [3, 2]}).to_csv(
        tsv, sep="\t", index=False
    )
    padded = namespace["pad_adata_with_tsv"](
        matrix, str(tsv), "gene", "control", np.random.RandomState(9), quiet=True
    )
    rng = np.random.RandomState(9)
    selected = np.concatenate(
        [rng.choice([0, 1], 3, replace=True), rng.choice([0, 1], 2, replace=True)]
    )
    np.testing.assert_array_equal(padded.X[2:], matrix.X[selected])
    assert padded.obs.gene.tolist() == ["control", "control", "A", "A", "A", "B", "B"]
    assert padded.obs.batch.tolist()[2:] == matrix.obs.batch.iloc[selected].tolist()
