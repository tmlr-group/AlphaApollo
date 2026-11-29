import anndata as ad
import numpy as np
import pandas as pd
import pytest

from examples.bio.frozen_ranking.capture_state import _write_controls


def test_public_state_controls_bind_the_positional_axis(tmp_path):
    features = ("HES4", "ISG15")
    real = ad.AnnData(
        np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32),
        obs=pd.DataFrame(
            {
                "gene": ["non-targeting", "HES4", "non-targeting"],
                "cell_line": ["k562", "k562", "k562"],
                "gem_group": ["1", "1", "2"],
            },
            index=["cell-a", "cell-b", "cell-c"],
        ),
        var=pd.DataFrame(index=["0", "1"]),
    )
    published = tmp_path / "adata_real.h5ad"
    out = tmp_path / "basal.h5ad"
    real.write_h5ad(published)

    _write_controls(published, features, out, control_cells=2)

    basal = ad.read_h5ad(out)
    assert tuple(basal.var_names) == features
    assert basal.obs_names.tolist() == ["cell-a", "cell-c"]
    assert basal.obs["gem_group"].tolist() == ["1", "2"]
    np.testing.assert_array_equal(basal.X, [[1, 2], [5, 6]])

    real.var_names = list(reversed(features))
    real.write_h5ad(published)
    with pytest.raises(ValueError, match="bound STATE feature order"):
        _write_controls(published, features, out, control_cells=2)
