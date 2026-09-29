"""In-container STATE operation request contract and baked-checkpoint checks."""

from __future__ import annotations

import hashlib

import pytest

from alphaapollo.common.execution.tools.bio import state_operation


def _request(**overrides: object) -> dict[str, object]:
    request = {
        "schema_version": 1,
        "tool_id": "state_predict",
        "call_id": "state-1",
        "inputs": [],
        "arguments": {
            "pert_col": "gene",
            "control_perturbation": "non-targeting",
            "celltype_col": "cell_line",
            "batch_col": "gem_group",
            "candidate_ids": ["G1", "G2"],
            "seed": 42,
            "expected_checkpoint_sha256": "a" * 64,
            "expected_model_spec_digest": "b" * 64,
            "tool_contract_version": "1",
        },
    }
    for key, value in overrides.items():
        if key == "arguments":
            request["arguments"].update(value)
        else:
            request[key] = value
    return request


def test_arguments_requires_seed_and_checkpoint_sha() -> None:
    args = dict(_request()["arguments"])
    args.pop("seed")
    with pytest.raises(ValueError, match="fixed contract"):
        state_operation._arguments({"arguments": args})


def test_arguments_rejects_non_integer_seed() -> None:
    with pytest.raises(ValueError, match="seed"):
        state_operation._arguments(_request(arguments={"seed": "42"}))


def test_arguments_rejects_invalid_checkpoint_sha() -> None:
    with pytest.raises(ValueError, match="expected_checkpoint_sha256"):
        state_operation._arguments(_request(arguments={"expected_checkpoint_sha256": "Z" * 64}))


def test_arguments_rejects_unsupported_tool_contract() -> None:
    with pytest.raises(ValueError, match="unsupported STATE tool contract"):
        state_operation._arguments(_request(arguments={"tool_contract_version": "2"}))


def test_verify_baked_checkpoint_mismatch_fails_closed(tmp_path, monkeypatch) -> None:
    checkpoint = tmp_path / "best.ckpt"
    checkpoint.write_bytes(b"fixture-bytes")
    monkeypatch.setattr(state_operation, "_CHECKPOINT", str(checkpoint))

    with pytest.raises(RuntimeError, match="checkpoint digest mismatch"):
        state_operation._verify_baked_checkpoint("0" * 64)


def test_verify_baked_checkpoint_matches(tmp_path, monkeypatch) -> None:
    checkpoint = tmp_path / "best.ckpt"
    checkpoint.write_bytes(b"fixture-bytes")
    monkeypatch.setattr(state_operation, "_CHECKPOINT", str(checkpoint))

    expected = hashlib.sha256(b"fixture-bytes").hexdigest()
    state_operation._verify_baked_checkpoint(expected)


def test_canonical_model_dir_is_used() -> None:
    assert state_operation._MODEL_DIR == "/models/state-model"
    assert state_operation._CHECKPOINT == "/models/state-model/checkpoints/best.ckpt"


@pytest.mark.parametrize("names", [["0", "1"], ["A", "B"]])
def test_restores_verified_gene_names_without_changing_values(tmp_path, names):
    import anndata as ad
    import numpy as np

    matrix = ad.AnnData(np.array([[1.0, 2.0], [3.0, 4.0]]))
    matrix.var_names = names
    path = tmp_path / "prediction.h5ad"
    matrix.write_h5ad(path)
    state_operation._restore_gene_axis(path, ["A", "B"])
    restored = ad.read_h5ad(path)
    assert restored.var_names.tolist() == ["A", "B"]
    np.testing.assert_array_equal(restored.X, matrix.X)


@pytest.mark.parametrize("names", [["B", "A"], ["0", "2"], ["0"]])
def test_refuses_unknown_or_wrong_sized_gene_axis(tmp_path, names):
    import anndata as ad
    import numpy as np

    matrix = ad.AnnData(np.ones((2, len(names))))
    matrix.var_names = names
    path = tmp_path / "prediction.h5ad"
    matrix.write_h5ad(path)
    with pytest.raises(ValueError, match="gene axis"):
        state_operation._restore_gene_axis(path, ["A", "B"])


def test_generated_sample_ids_keep_repeated_source_aliases(tmp_path):
    import anndata as ad
    import numpy as np

    matrix = ad.AnnData(np.array([[1.0], [2.0]]))
    matrix.obs_names = ["same_basal", "same_basal"]
    path = tmp_path / "generated.h5ad"
    matrix.write_h5ad(path)
    identity = {"control": "non-targeting", "expression_space": "checkpoint_native_X_hvg"}
    with pytest.warns(UserWarning, match="Observation names are not unique"):
        state_operation._restore_gene_axis(path, ["G"], expression_contract=identity)
    restored = ad.read_h5ad(path)
    assert restored.obs_names.is_unique
    assert restored.obs.source_obs_name.tolist() == ["same_basal", "same_basal"]
    assert dict(restored.uns["apollo_expression"]) == identity
    np.testing.assert_array_equal(restored.X, matrix.X)


def test_missing_basal_contract_fails_before_native_inference(tmp_path, monkeypatch):
    import json

    import anndata as ad
    import numpy as np

    basal = tmp_path / "basal.h5ad"
    matrix = ad.AnnData(np.ones((1, 1)), obs={"gene": ["non-targeting"], "cell_line": ["k562"]})
    matrix.var_names = ["G"]
    matrix.write_h5ad(basal)
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"gene_axis": ["G"]}))
    monkeypatch.setattr(state_operation, "_PUBLIC_MAPPING", str(mapping))
    monkeypatch.setattr(state_operation, "_verify_baked_checkpoint", lambda _: None)
    monkeypatch.setattr(state_operation, "_input_path", lambda *args: str(basal))
    monkeypatch.setattr(
        state_operation,
        "verify_state_image_identity",
        lambda **kwargs: {
            "model_spec_digest": "b" * 64,
            "tool_contract_version": "1",
            "model_spec": {
                "checkpoint_sha256": "a" * 64,
                "public_mapping_digest": "c" * 64,
                "gene_axis_digest": "d" * 64,
                "cell_context": "k562",
            },
        },
    )

    def unexpected(*args, **kwargs):
        raise AssertionError("must not launch STATE")

    monkeypatch.setattr(state_operation.subprocess, "run", unexpected)
    with pytest.raises(ValueError, match="basal expression identity"):
        state_operation.run_state(_request())
