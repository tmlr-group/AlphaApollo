"""Unit tests for ``response_matrix_inspect`` — no GPU, real h5ad fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.bio import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    BioScientificToolExecutor,
    StatePrediction,
)

anndata = pytest.importorskip("anndata", reason="needs the optional bio extra")


class FakeState:
    def __init__(self, predicted_cells) -> None:
        self.predicted_cells = predicted_cells

    def __call__(self, **kwargs):
        return StatePrediction(
            data={"effects": {"G1": 0.5, "G2": -0.2}},
            predicted_cells=self.predicted_cells,
        )


def _write_matrix_h5ad(path: Path, shape: tuple[int, int], sparse: bool) -> Path:
    import anndata as ad
    from scipy import sparse as sp

    rows, cols = shape
    if sparse:
        x = sp.csr_matrix(np.ones(shape, dtype=np.float32))
    else:
        x = np.ones(shape, dtype=np.float32)
    adata = ad.AnnData(
        X=x,
        obs=pd.DataFrame({"gene": ["G1"] * rows}, index=[f"c{i}" for i in range(rows)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(cols)]),
    )
    adata.write_h5ad(path)
    return path


def _setup(tmp_path, *, sparse: bool):
    store = ArtifactStore(tmp_path / "artifacts")
    matrix_path = _write_matrix_h5ad(tmp_path / "pred.h5ad", (8, 120), sparse=sparse)
    predicted_cells = store.ref(
        store.put_file(matrix_path, type_=PREDICTED_CELLS_ARTIFACT_TYPE, created_by="fixture")
    )
    state = FakeState(predicted_cells)
    executor = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=state,
        benchmark_validator=lambda **k: {"recall_at_budget": 0.5},
        state_revision="state@frozen",
        benchmark_revision="perturbhd@frozen",
        frozen_candidate_ids=("G1", "G2"),
        allowed_tool_ids=("state_predict", "response_matrix_inspect"),
    )
    context = ExecutionContext(session_id="bio-run")
    return store, executor, context


def _run_state_predict(executor, context, basal_artifact_id: str) -> dict:
    req = ToolRequest(
        call_id="c1",
        tool_id="state_predict",
        arguments={"basal_artifact_id": basal_artifact_id, "candidate_ids": ["G1", "G2"]},
    )
    resp = executor.execute(req, context)
    assert resp.exit_code == 0, resp.stderr
    return json.loads(resp.stdout)


def test_response_matrix_inspect_returns_dimensions_only(tmp_path):
    store, executor, context = _setup(tmp_path, sparse=False)

    # First produce a manifest via state_predict.
    basal = store.put(b"{}", type_="application/json", created_by="fixture")
    basal_ref = store.ref(basal)
    executor.grant_artifact(basal_ref)
    predicted = _run_state_predict(executor, context, basal_ref.id)
    manifest_id = predicted["result"]["response_manifest_artifact_id"]

    req = ToolRequest(
        call_id="c2",
        tool_id="response_matrix_inspect",
        arguments={"response_manifest_artifact_id": manifest_id},
    )
    resp = executor.execute(req, context)
    assert resp.exit_code == 0, resp.stderr
    data = json.loads(resp.stdout)

    assert data["ndim"] == 2
    assert data["shape"] == [8, 120]
    assert data["axes"] == [
        {"name": "cell", "size": 8},
        {"name": "gene", "size": 120},
    ]
    assert data["dtype"] == "float32"
    assert data["storage"] == "dense"
    assert data["candidate_count"] == 2
    # Never expose values, candidate identifiers, obs/var contents, or paths.
    text = resp.stdout
    assert "G1" not in text
    assert "G2" not in text
    assert "/" not in text


def test_response_matrix_inspect_detects_sparse_storage(tmp_path):
    store, executor, context = _setup(tmp_path, sparse=True)
    basal = store.put(b"{}", type_="application/json", created_by="fixture")
    basal_ref = store.ref(basal)
    executor.grant_artifact(basal_ref)
    predicted = _run_state_predict(executor, context, basal_ref.id)
    manifest_id = predicted["result"]["response_manifest_artifact_id"]

    req = ToolRequest(
        call_id="c2",
        tool_id="response_matrix_inspect",
        arguments={"response_manifest_artifact_id": manifest_id},
    )
    data = json.loads(executor.execute(req, context).stdout)
    assert data["storage"] == "csr"
    assert data["shape"] == [8, 120]


def test_response_matrix_inspect_rejects_ungranted_manifest(tmp_path):
    store, executor, context = _setup(tmp_path, sparse=False)
    req = ToolRequest(
        call_id="c1",
        tool_id="response_matrix_inspect",
        arguments={"response_manifest_artifact_id": "nonexistent"},
    )
    resp = executor.execute(req, context)
    assert resp.exit_code != 0
