from pathlib import Path

from alphaapollo.common.execution import ArtifactStore
from examples.bio.state_sandbox_smoke import _retain_prediction


def test_retain_prediction_publishes_verified_matrix(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    ref = store.ref(
        store.put(
            b"real-state-matrix",
            type_="application/x-anndata+h5ad",
            created_by="test",
        )
    )
    output = tmp_path / "run/private-preparation/state-predicted.h5ad"

    _retain_prediction(store, ref, output)

    assert output.read_bytes() == b"real-state-matrix"
