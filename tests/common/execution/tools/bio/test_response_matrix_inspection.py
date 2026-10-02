"""Unit tests for ``response_matrix_inspect`` — no GPU, real h5ad fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest, ToolResponse
from alphaapollo.common.execution.tools.bio import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    BioScientificToolExecutor,
    StatePrediction,
)

anndata = pytest.importorskip("anndata", reason="needs the optional bio extra")
pd = pytest.importorskip("pandas", reason="needs the optional bio extra")


class FakeState:
    def __init__(self, predicted_cells) -> None:
        self.predicted_cells = predicted_cells

    def __call__(self, **kwargs):
        return StatePrediction(
            data={"effects": {"G1": 0.5, "G2": -0.2}},
            predicted_cells=self.predicted_cells,
        )


class FakeResponseMatrixSandbox:
    """Test-only operation double; BioToolSandbox itself is covered separately."""

    tool_id = "response_matrix_inspect"

    def __init__(self, store: ArtifactStore) -> None:
        self._store = store

    def execute(self, *, request, context, input_artifacts) -> ToolResponse:
        del context
        import io

        import scipy.sparse as sp

        adata = anndata.read_h5ad(io.BytesIO(self._store.get(input_artifacts["matrix"])))
        storage = (
            "csr"
            if sp.isspmatrix_csr(adata.X)
            else "csc"
            if sp.isspmatrix_csc(adata.X)
            else "dense"
        )
        evidence_ref = self._store.ref(
            self._store.put(
                b"{}", type_="application/vnd.alphaapollo.bio.evidence+json", created_by="test"
            )
        )
        receipt = {
            "image_digest": f"sha256:{'a' * 64}",
            "policy_digest": f"sha256:{'b' * 64}",
            "request_digest": f"sha256:{'c' * 64}",
            "output_digest": f"sha256:{'d' * 64}",
            "exit_code": 0,
            "timed_out": False,
            "duration_ms": 1,
            "cost_usd": None,
            "cost_unavailable": True,
        }
        result = {
            "ndim": 2,
            "shape": list(adata.shape),
            "axes": [
                {"name": "cell", "size": int(adata.shape[0])},
                {"name": "gene", "size": int(adata.shape[1])},
            ],
            "dtype": str(adata.X.dtype),
            "storage": storage,
            "candidate_count": request.arguments["candidate_count"],
        }
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=json.dumps(
                {
                    "result": result,
                    "artifacts": [],
                    "sandbox_receipt": receipt,
                    "evidence_artifact_id": evidence_ref.id,
                }
            ),
            artifacts=(evidence_ref,),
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
    basal = store.ref(
        store.put(b'{"cells":[[0.0,1.0]]}', type_="application/json", created_by="fixture")
    )
    executor = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=state,
        benchmark_validator=lambda **k: {"recall_at_budget": 0.5},
        state_revision="state@frozen",
        benchmark_revision="perturbhd@frozen",
        frozen_candidate_ids=("G1", "G2"),
        state_basal_artifact=basal,
        allowed_tool_ids=("state_predict", "response_matrix_inspect"),
        response_matrix_sandbox=FakeResponseMatrixSandbox(store),
    )
    context = ExecutionContext(session_id="bio-run")
    return store, executor, context


def _run_state_predict(executor, context) -> dict:
    req = ToolRequest(
        call_id="c1",
        tool_id="state_predict",
        arguments={"candidate_ids": ["G1", "G2"]},
    )
    resp = executor.execute(req, context)
    assert resp.exit_code == 0, resp.stderr
    return json.loads(resp.stdout)


def test_response_matrix_inspect_returns_dimensions_only(tmp_path):
    store, executor, context = _setup(tmp_path, sparse=False)

    # First produce a manifest via state_predict.
    predicted = _run_state_predict(executor, context)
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
    assert data["sandbox_receipt"]["image_digest"] == f"sha256:{'a' * 64}"
    assert resp.artifacts
    # Never expose values, candidate identifiers, obs/var contents, or paths.
    text = resp.stdout
    assert "G1" not in text
    assert "G2" not in text
    assert "/" not in text


def test_response_matrix_inspect_detects_sparse_storage(tmp_path):
    store, executor, context = _setup(tmp_path, sparse=True)
    predicted = _run_state_predict(executor, context)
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
