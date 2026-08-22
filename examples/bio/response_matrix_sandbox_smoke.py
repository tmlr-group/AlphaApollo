"""Run dense and sparse H5AD fixtures through the real BioToolSandbox."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse

from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.bio import create_response_matrix_sandbox

_MEDIA_TYPE = "application/x-anndata+h5ad"


def _run_fixture(*, root: Path, image: str, storage: str) -> dict:
    matrix = np.arange(24, dtype=np.float32).reshape(4, 6)
    values = sparse.csr_matrix(matrix) if storage == "csr" else matrix
    path = root / f"{storage}.h5ad"
    ad.AnnData(X=values).write_h5ad(path)
    store = ArtifactStore(root / f"artifacts-{storage}")
    matrix_ref = store.ref(store.put_file(path, type_=_MEDIA_TYPE, created_by="bio-smoke"))
    sandbox = create_response_matrix_sandbox(
        image=image,
        artifact_store=store,
        captured=False,
    )
    response = sandbox.execute(
        request=ToolRequest(
            call_id=f"matrix-{storage}",
            tool_id="response_matrix_inspect",
            arguments={"candidate_count": 2},
        ),
        context=ExecutionContext(session_id="bio-sandbox-smoke", branch_id="smoke"),
        input_artifacts={"matrix": matrix_ref},
    )
    if response.exit_code != 0:
        raise RuntimeError(response.stderr)
    return json.loads(response.stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="digest-pinned scientific-tool image")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="apollo-bio-sandbox-smoke-") as directory:
        results = {
            storage: _run_fixture(root=Path(directory), image=args.image, storage=storage)
            for storage in ("dense", "csr")
        }
    print(json.dumps(results, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
