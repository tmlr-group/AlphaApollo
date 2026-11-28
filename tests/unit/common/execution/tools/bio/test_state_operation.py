"""In-container STATE operation request contract and baked-checkpoint checks."""

from __future__ import annotations

import hashlib
import subprocess

import pytest

from alphaapollo.domains.bio.tools import state_operation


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


def test_a_failed_state_cli_raises_with_its_bounded_stderr_tail(tmp_path, monkeypatch) -> None:
    arguments = _request()["arguments"]
    monkeypatch.setattr(state_operation, "_verify_baked_checkpoint", lambda _digest: None)
    monkeypatch.setattr(
        state_operation,
        "verify_state_image_identity",
        lambda **_: {
            "model_spec_digest": arguments["expected_model_spec_digest"],
            "tool_contract_version": "1",
        },
    )
    monkeypatch.setattr(state_operation, "_OUTPUT", tmp_path / "outputs" / "predicted.h5ad")
    stderr = b"progress\n" * 2000 + (
        b"StrictDataclassClassValidationError: hidden size (328) is not a multiple of "
        b"the number of attention heads (12)\n"
    )
    monkeypatch.setattr(
        state_operation.subprocess,
        "run",
        lambda command, **_: subprocess.CompletedProcess(command, 1, b"", stderr),
    )
    request = _request(
        inputs=[
            {"logical_name": "basal", "relative_path": "inputs/basal.h5ad"},
            {"logical_name": "candidates", "relative_path": "inputs/candidates.tsv"},
        ]
    )

    with pytest.raises(RuntimeError) as raised:
        state_operation.run_state(request)

    message = str(raised.value)
    assert message.startswith("STATE backend failed (exit 1): [truncated] ")
    assert message.endswith("the number of attention heads (12)")
    assert len(message.encode()) < state_operation._STDERR_TAIL_BYTES + 100


def test_a_silent_state_cli_failure_says_so() -> None:
    assert state_operation._stderr_tail(b"") == "no stderr output"
    assert state_operation._stderr_tail(b"  boom \n") == "boom"


@pytest.mark.parametrize("suffix", [b"", b"\nRuntimeError: hook failed"])
def test_state_stderr_tail_discards_a_partially_cut_private_path(suffix):
    from alphaapollo.domains.bio.tools.sandbox_diagnostics import bounded_diagnostic

    stderr = b"/srv/private/" + b"private-component/" * 160 + suffix
    tail = state_operation._stderr_tail(stderr)
    assert tail == "[truncated] " + (
        "RuntimeError: hook failed" if suffix else "no complete stderr line"
    )
    assert "private-component" not in bounded_diagnostic(tail)


@pytest.mark.parametrize("prefix", [b'Authorization: Digest username="', b'{"api_key": "'])
def test_state_stderr_tail_discards_a_cut_structured_credential_line(prefix):
    from alphaapollo.domains.bio.tools.sandbox_diagnostics import bounded_diagnostic

    stderr = prefix + b"x" * 3000 + b'", response="fixture-secret-value"\nRuntimeError: hook failed'
    assert bounded_diagnostic(state_operation._stderr_tail(stderr)) == (
        "[truncated] RuntimeError: hook failed"
    )
