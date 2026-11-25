from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pytest
from alphadiana.data_preprocess.bio.perturbhd.contracts import PerturbHDSplitManifest

from examples.bio.frozen_ranking.fit_public import _training_matrix


def test_public_fit_reads_only_outcomes_from_current_train():
    dataset = "replogle_k562_essential_full"
    members = tuple(
        {"perturbation": gene, "split": split}
        for gene, split in (("A", "train"), ("B", "train"), ("C", "val"), ("D", "test"))
    )
    membership = PerturbHDSplitManifest.model_validate(
        {
            "dataset_id": dataset,
            "unit_id": f"{dataset}-seed1",
            "seed": 1,
            "evidence_source": "artifact-derived",
            "generator_revision": "fixture",
            "environment_digest": "sha256:" + "e" * 64,
            "members": members,
        }
    )
    parquet = ds.dataset(
        pa.table(
            {
                "pert": pa.array(["D", "B", "A", "C", "A", "B"]).dictionary_encode(),
                "pheno": pa.array(["unseen", "H2", "H1", "unseen", "H2", "H1"]).dictionary_encode(),
                "mean_diff": [None, 0.4, 0.1, float("nan"), 0.2, 0.3],
                "split-1": ["test", "train", "train", "val", "train", "train"],
            }
        )
    )
    counts = {"train_genes": 2, "val_genes": 1, "test_genes": 1, "hallmarks": 2}

    train_ids, hallmarks, effects = _training_matrix(parquet, membership, "split-1", counts)

    assert train_ids == ("A", "B")
    assert hallmarks == ("H1", "H2")
    np.testing.assert_array_equal(effects, [[0.1, 0.2], [0.3, 0.4]])

    wrong = membership.model_dump()
    wrong["members"][2]["split"] = "test"
    wrong["members"][3]["split"] = "val"
    with pytest.raises(ValueError, match="val membership differs"):
        _training_matrix(parquet, PerturbHDSplitManifest.model_validate(wrong), "split-1", counts)
