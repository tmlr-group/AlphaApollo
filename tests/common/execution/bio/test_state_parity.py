"""Tests for frozen batch manifest and native/Apollo parity comparison."""

from __future__ import annotations

import json

import numpy as np
import pytest

from alphaapollo.common.execution.bio.state_parity import (
    compare_state_outputs,
    load_frozen_state_batch_manifest,
)


def _write_manifest(path, *, batches=None, **overrides):
    payload = {
        "schema_version": 1,
        "source_h5ad_sha256": "a" * 64,
        "perturbation_axis_digest": "b" * 64,
        "gene_axis_digest": "c" * 64,
        "batches": [
            {
                "perturbation": "PERT1",
                "target_obs_names": ["cell_1", "cell_2"],
                "control_obs_names": ["ctrl_1", "ctrl_2"],
            }
        ]
        if batches is None
        else batches,
    }
    payload.update(overrides)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_manifest_loads_valid(tmp_path):
    path = tmp_path / "manifest.json"
    _write_manifest(path)
    manifest = load_frozen_state_batch_manifest(path)
    assert manifest.schema_version == 1
    assert len(manifest.batches) == 1
    assert manifest.batches[0].target_obs_names == ("cell_1", "cell_2")


@pytest.mark.parametrize(
    "overrides",
    [
        {"batches": []},
        {"batches": [{"perturbation": "P", "target_obs_names": ["a"], "control_obs_names": []}]},
        {
            "batches": [
                {
                    "perturbation": "P",
                    "target_obs_names": ["a"],
                    "control_obs_names": ["b"],
                    "extra": 1,
                }
            ]
        },
        {"source_h5ad_sha256": "short"},
    ],
)
def test_manifest_rejects_invalid(tmp_path, overrides):
    path = tmp_path / "manifest.json"
    _write_manifest(path, **overrides)
    with pytest.raises(ValueError):
        load_frozen_state_batch_manifest(path)


def test_manifest_rejects_duplicate_target(tmp_path):
    path = tmp_path / "manifest.json"
    _write_manifest(
        path,
        batches=[
            {"perturbation": "P", "target_obs_names": ["a"], "control_obs_names": ["b"]},
            {"perturbation": "Q", "target_obs_names": ["a"], "control_obs_names": ["c"]},
        ],
    )
    with pytest.raises(ValueError):
        load_frozen_state_batch_manifest(path)


def _h5ad(rows, values):
    ad = pytest.importorskip("anndata")
    obs = {"pert_cell_barcode": [r[0] for r in rows]}
    return ad.AnnData(X=np.asarray(values, dtype=np.float32), obs=obs)


def test_compare_byte_identical(tmp_path):
    rows = [("cell_1",), ("cell_2",)]
    values = [[0.0, 1.0], [2.0, 3.0]]
    left = _h5ad(rows, values)
    right = _h5ad(rows, values)
    left_path = tmp_path / "left.h5ad"
    right_path = tmp_path / "right.h5ad"
    left.write_h5ad(left_path)
    right.write_h5ad(right_path)
    result = compare_state_outputs(left_path, right_path)
    assert result["disposition"] == "Pass"
    assert result["byte_identical"] is True
    assert result["identity_one_to_one"] is True


def test_compare_fail_on_value_difference(tmp_path):
    rows = [("cell_1",), ("cell_2",)]
    left = _h5ad(rows, [[0.0, 1.0], [2.0, 3.0]])
    right = _h5ad(rows, [[0.0, 1.0], [2.0, 9.0]])
    left_path = tmp_path / "left.h5ad"
    right_path = tmp_path / "right.h5ad"
    left.write_h5ad(left_path)
    right.write_h5ad(right_path)
    result = compare_state_outputs(left_path, right_path)
    assert result["disposition"] == "Fail"
    assert result["identity_one_to_one"] is True


def test_compare_inconclusive_when_identity_not_one_to_one(tmp_path):
    left = _h5ad([("cell_1",), ("cell_2",)], [[0.0], [1.0]])
    right = _h5ad([("cell_1",), ("cell_3",)], [[0.0], [1.0]])
    left_path = tmp_path / "left.h5ad"
    right_path = tmp_path / "right.h5ad"
    left.write_h5ad(left_path)
    right.write_h5ad(right_path)
    result = compare_state_outputs(left_path, right_path)
    assert result["disposition"] == "Inconclusive"
    assert result["identity_one_to_one"] is False
