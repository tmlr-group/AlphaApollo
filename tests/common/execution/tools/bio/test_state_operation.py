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
