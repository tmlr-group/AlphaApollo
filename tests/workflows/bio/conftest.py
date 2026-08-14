from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

# The bio extra is optional (`pip install -e ".[bio]"`), and CI installs `.[dev]`,
# which does not include it. A bare import here does not skip these tests, it
# aborts collection for the *whole* suite -- pytest stops at the first conftest
# that raises. Skipping from the conftest skips this directory and leaves the
# rest of the run intact.
#
# pandas is on this list because it is not a dependency of this project at all:
# it arrives transitively with anndata, so it is exactly as optional. Only numpy
# above is a core dependency. Anything imported before these two lines has to be
# something `.[dev]` alone installs.
anndata = pytest.importorskip("anndata", reason="needs the optional bio extra")
pd = pytest.importorskip("pandas", reason="needs the optional bio extra")

# More genes than score.TOP_K, so deg_overlap is a real subset rather than 1.0 always.
GENES = [f"G{i:03d}" for i in range(120)]
GENE_PERTS = ["non-targeting", "TP53", "MYC", "EGFR"]
# Literals copied verbatim from ST-HVG-Tahoe's pert_onehot_map.pt: the repr of a
# one-element list of tuples, with ", " separators. (R)-Verapamil is kept because its
# own parentheses and hyphen are exactly what a hand-rolled formatter gets wrong.
DRUG_PERTS = [
    "[('DMSO_TF', 0.0, 'uM')]",
    "[('(R)-Verapamil (hydrochloride)', 0.05, 'uM')]",
    "[('Paclitaxel', 1.0, 'uM')]",
    "[('Doxorubicin', 0.5, 'uM')]",
]
# Names copied from ST-HVG-Parse's pert_onehot_map.pt. Hyphens and greek letters
# spelled out are how that release writes them.
CYTOKINE_PERTS = ["PBS", "IFN-alpha1", "IL-2", "TNF-alpha"]


def write_adata(path: Path, pert_col: str, perts: list[str], cells_per_pert: int = 6) -> Path:
    rng = np.random.default_rng(0)
    labels = [p for p in perts for _ in range(cells_per_pert)]
    x = rng.gamma(2.0, 1.0, size=(len(labels), len(GENES))).astype(np.float32)
    # Give each perturbation its own reproducible offset so scores are not noise.
    for i, label in enumerate(labels):
        x[i] += np.random.default_rng(abs(hash(label)) % 2**32).normal(0, 0.5, len(GENES))
    adata = anndata.AnnData(
        X=x,
        obs=pd.DataFrame({pert_col: labels}, index=[f"cell{i}" for i in range(len(labels))]),
        var=pd.DataFrame(index=GENES),
    )
    adata.write_h5ad(path)
    return path


@pytest.fixture
def gene_adata(tmp_path: Path) -> Path:
    return write_adata(tmp_path / "gene.h5ad", "gene", GENE_PERTS)


@pytest.fixture
def molecular_adata(tmp_path: Path) -> Path:
    return write_adata(tmp_path / "molecular.h5ad", "drugname_drugconc", DRUG_PERTS)


@pytest.fixture
def cytokine_adata(tmp_path: Path) -> Path:
    return write_adata(tmp_path / "cytokine.h5ad", "cytokine", CYTOKINE_PERTS)


@pytest.fixture
def released_pair(tmp_path: Path) -> Path:
    """A real/pred pair named the way the STATE release names its eval outputs."""
    real = write_adata(tmp_path / "k562_real_mini.h5ad", "gene", GENE_PERTS)
    write_adata(tmp_path / "k562_pred_mini.h5ad", "gene", GENE_PERTS, cells_per_pert=4)
    return real


@pytest.fixture
def checkpoint_dir(tmp_path: Path) -> Path:
    """A model dir carrying a pert map that knows only some of the fixture's genes."""
    import torch

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    torch.save(
        {"non-targeting": 0, "TP53": 1, "MYC": 2},
        model_dir / "pert_onehot_map.pt",
    )
    return model_dir
