"""Tests for receipt-backed frozen STATE batch parity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alphacore.environments.bio.state_model import load_state_model_binding
from alphadiana.data_preprocess.bio.state_mapping import load_state_public_mapping

from alphaapollo.domains.bio.runtime.state_parity import (
    compare_state_outputs,
    create_state_parity_sandbox,
    load_frozen_state_batch_manifest,
    run_state_parity,
)
from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest, ToolResponse


def _axis_digest(values):
    encoded = json.dumps(values, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _write_manifest(path, *, batches=None, **overrides):
    if batches is None:
        batches = [
            {
                "batch_index": 0,
                "perturbation": "PERT1",
                "target_obs_names": ["cell_1", "cell_2"],
                "control_obs_names": ["control_B", "control_A"],
                "batch_indices": [1, 0],
                "cell_set_len": 256,
                "input_type": "X_hvg",
            }
        ]
    axis = []
    for batch in batches:
        if batch["perturbation"] not in axis:
            axis.append(batch["perturbation"])
    payload = {
        "schema_version": 2,
        "source_h5ad_sha256": "a" * 64,
        "perturbation_axis_digest": _axis_digest(axis),
        "gene_axis_digest": "c" * 64,
        "input_type": "X_hvg",
        "batches": batches,
    }
    payload.update(overrides)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_manifest_preserves_observed_batch_boundaries_controls_and_input(tmp_path):
    path = tmp_path / "manifest.json"
    batches = [
        {
            "batch_index": 0,
            "perturbation": "P",
            "target_obs_names": ["p1"],
            "control_obs_names": ["control_B"],
            "batch_indices": [1],
            "cell_set_len": 128,
            "input_type": "X_hvg",
        },
        {
            "batch_index": 1,
            "perturbation": "P",
            "target_obs_names": ["p2"],
            "control_obs_names": ["control_A"],
            "batch_indices": [0],
            "cell_set_len": 128,
            "input_type": "X_hvg",
        },
    ]
    _write_manifest(path, batches=batches)

    manifest = load_frozen_state_batch_manifest(path)

    assert len(manifest.batches) == 2
    assert manifest.batches[0].control_obs_names == ("control_B",)
    assert manifest.batches[1].control_obs_names == ("control_A",)
    assert manifest.batches[0].batch_indices == (1,)
    assert manifest.batches[1].batch_indices == (0,)
    assert manifest.batches[0].cell_set_len == 128
    assert manifest.input_type == "X_hvg"


@pytest.mark.parametrize(
    "overrides",
    [
        {"schema_version": 1},
        {"batches": []},
        {"input_type": "embedding"},
        {"perturbation_axis_digest": "b" * 64},
        {"source_h5ad_sha256": "short"},
    ],
)
def test_manifest_rejects_invalid_identity(tmp_path, overrides):
    path = tmp_path / "manifest.json"
    _write_manifest(path, **overrides)
    with pytest.raises(ValueError):
        load_frozen_state_batch_manifest(path)


def test_manifest_rejects_reconstructed_or_oversized_batches(tmp_path):
    path = tmp_path / "manifest.json"
    batches = [
        {
            "batch_index": 1,
            "perturbation": "P",
            "target_obs_names": ["p1", "p2"],
            "control_obs_names": ["control_A", "control_B"],
            "batch_indices": [0, 1],
            "cell_set_len": 1,
            "input_type": "X_hvg",
        }
    ]
    _write_manifest(path, batches=batches)
    with pytest.raises(ValueError):
        load_frozen_state_batch_manifest(path)


def _h5ad(rows, values, genes=("g1", "g2")):
    ad = pytest.importorskip("anndata")
    obs = {"pert_cell_barcode": rows}
    return ad.AnnData(
        X=np.asarray(values, dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(index=list(genes)),
    )


def _write_pair(tmp_path, left, right):
    left_path = tmp_path / "left.h5ad"
    right_path = tmp_path / "right.h5ad"
    left.write_h5ad(left_path)
    right.write_h5ad(right_path)
    return left_path, right_path


def test_compare_exact_is_the_default(tmp_path):
    left, right = _write_pair(
        tmp_path,
        _h5ad(["c1", "c2"], [[0.0, 1.0], [2.0, 3.0]]),
        _h5ad(["c1", "c2"], [[0.0, 1.0], [2.0, 3.000001]]),
    )
    result = compare_state_outputs(left, right)
    assert result["disposition"] == "Fail"
    assert result["within_tolerance"] is None


def test_compare_tolerance_must_be_explicit(tmp_path):
    left, right = _write_pair(
        tmp_path,
        _h5ad(["c1", "c2"], [[0.0, 1.0], [2.0, 3.0]]),
        _h5ad(["c1", "c2"], [[0.0, 1.0], [2.0, 3.000001]]),
    )
    result = compare_state_outputs(left, right, rtol=1e-4, atol=1e-5)
    assert result["disposition"] == "Pass"
    assert result["exact"] is False
    assert result["within_tolerance"] is True


def test_compare_reversed_var_names_is_inconclusive(tmp_path):
    left, right = _write_pair(
        tmp_path,
        _h5ad(["c1", "c2"], [[0.0, 1.0], [2.0, 3.0]], genes=("g1", "g2")),
        _h5ad(["c1", "c2"], [[0.0, 1.0], [2.0, 3.0]], genes=("g2", "g1")),
    )
    result = compare_state_outputs(left, right)
    assert result["disposition"] == "Inconclusive"
    assert result["gene_axis_identical"] is False


@pytest.mark.parametrize("tolerance", [False, True])
def test_compare_empty_gene_axis_is_inconclusive(tmp_path, tolerance):
    left, right = _write_pair(
        tmp_path,
        _h5ad(["c1"], [[]], genes=()),
        _h5ad(["c1"], [[]], genes=()),
    )
    kwargs = {"rtol": 1e-4, "atol": 1e-5} if tolerance else {}
    result = compare_state_outputs(left, right, **kwargs)
    assert result["identity_one_to_one"] is True
    assert result["gene_axis_identical"] is True
    assert result["disposition"] == "Inconclusive"
    assert result["exact"] is False
    assert result["within_tolerance"] is None
    assert "empty gene axis" in result["reason"]
    assert "max_abs_error" not in result


def test_compare_measured_zero_values_is_exact(tmp_path):
    left, right = _write_pair(
        tmp_path,
        _h5ad(["c1"], [[0.0, 0.0]]),
        _h5ad(["c1"], [[0.0, 0.0]]),
    )
    result = compare_state_outputs(left, right)
    assert result["disposition"] == "Pass"
    assert result["exact"] is True
    assert result["max_abs_error"] == result["mae"] == result["rmse"] == 0.0
    assert result["exact_element_fraction"] == 1.0


class _MismatchBackend:
    released = False
    exec_calls = 0

    @property
    def image_digest(self):
        return f"sha256:{'f' * 64}"

    def exec_argv(self, _argv):
        self.exec_calls += 1
        raise AssertionError("no command may run after an image identity mismatch")

    def release(self):
        self.released = True


class _Manager:
    def __init__(self, backend):
        self.backend = backend

    def acquire(self, **_kwargs):
        return self.backend


def _binding():
    root = Path(__file__).resolve().parents[5]
    return load_state_model_binding(
        root / "alphaapollo/configs/domains/bio/state/models/state-fewshot-k562.yaml"
    )


def test_image_digest_mismatch_fails_before_inference(tmp_path):
    binding = _binding()
    store = ArtifactStore(tmp_path / "artifacts")
    backend = _MismatchBackend()
    sandbox = create_state_parity_sandbox(
        binding,
        artifact_store=store,
        gpus=("0",),
        manager=_Manager(backend),
    )
    refs = {}
    for name, media_type in (
        ("source", "application/x-anndata+h5ad"),
        ("frozen_toml", "application/toml"),
        ("config", "application/yaml"),
    ):
        refs[name] = store.ref(store.put(name.encode(), type_=media_type, created_by="test"))
    response = sandbox.execute(
        request=ToolRequest(call_id="parity", tool_id="state_parity"),
        context=ExecutionContext(session_id="test"),
        input_artifacts=refs,
    )
    assert response.exit_code != 0
    assert backend.exec_calls == 0
    assert backend.released is True


class _SuccessfulParitySandbox:
    def __init__(self, store, source_sha, gene_digest, perturbation, *, mutate_replay_2):
        self.store = store
        self.source_sha = source_sha
        self.gene_digest = gene_digest
        self.perturbation = perturbation
        self.mutate_replay_2 = mutate_replay_2

    def execute(self, **kwargs):
        manifest_path = self.store.root.parent / "manifest.json"
        _write_manifest(
            manifest_path,
            source_h5ad_sha256=self.source_sha,
            gene_axis_digest=self.gene_digest,
            batches=[
                {
                    "batch_index": 0,
                    "perturbation": self.perturbation,
                    "target_obs_names": ["cell_1", "cell_2"],
                    "control_obs_names": ["control_B", "control_A"],
                    "batch_indices": [1, 0],
                    "cell_set_len": 256,
                    "input_type": "X_hvg",
                }
            ],
        )
        files = {"native-manifest.json": manifest_path}
        for name, values in {
            "native-adata-pred.h5ad": [[1.0, 2.0], [3.0, 4.0]],
            "apollo-adata-pred-1.h5ad": [[1.0, 2.0], [3.0, 4.0]],
            "apollo-adata-pred-2.h5ad": (
                [[1.0, 2.0], [3.0, 4.5]] if self.mutate_replay_2 else [[1.0, 2.0], [3.0, 4.0]]
            ),
            "apollo-adata-pred-3.h5ad": [[1.0, 2.0], [3.0, 4.0]],
        }.items():
            path = self.store.root.parent / name
            _h5ad(["cell_1", "cell_2"], values).write_h5ad(path)
            files[name] = path
        runtime = self.store.root.parent / "runtime-evidence.json"
        runtime.write_text("{}", encoding="utf-8")
        files[runtime.name] = runtime
        refs = [
            self.store.ref(self.store.put_file(path, type_=_media(name), created_by="test"))
            for name, path in files.items()
        ]
        output_sha256s = {name: ref.hash for name, ref in zip(files, refs, strict=True)}
        evidence = self.store.ref(
            self.store.put(
                b"{}", type_="application/vnd.alphaapollo.bio.evidence+json", created_by="test"
            )
        )
        refs.append(evidence)
        receipt = {
            "image_digest": _binding().image_reference.rsplit("@", 1)[1],
            "policy_digest": f"sha256:{'1' * 64}",
            "request_digest": f"sha256:{'2' * 64}",
            "output_digest": f"sha256:{'3' * 64}",
            "exit_code": 0,
            "timed_out": False,
            "duration_ms": 1,
            "cost_usd": None,
            "cost_unavailable": True,
        }
        body = {
            "result": {
                "model_spec_digest": _binding().model_spec_digest,
                "input_type": "X_hvg",
                "replay_count": 3,
                "input_sha256s": {
                    name: ref.hash for name, ref in kwargs["input_artifacts"].items()
                },
                "output_sha256s": output_sha256s,
                "commands": [
                    {"argv": ["state", "tx", "predict"], "duration_ms": 1, "exit_code": 0},
                    {"argv": ["state", "tx", "infer", "1"], "duration_ms": 1, "exit_code": 0},
                    {"argv": ["state", "tx", "infer", "2"], "duration_ms": 1, "exit_code": 0},
                    {"argv": ["state", "tx", "infer", "3"], "duration_ms": 1, "exit_code": 0},
                ],
                "runtime": {"arc_state": "0.11.1"},
            },
            "sandbox_receipt": receipt,
            "evidence_artifact_id": evidence.id,
        }
        return ToolResponse(
            call_id="state-parity",
            tool_id="state_parity",
            stdout=json.dumps(body),
            artifacts=tuple(refs),
        )


def _media(filename):
    return "application/x-anndata+h5ad" if filename.endswith(".h5ad") else "application/json"


@pytest.mark.parametrize("mutate_replay_2, expected", [(False, "Pass"), (True, "Fail")])
def test_all_three_replays_gate_result_and_receipt_is_retained(
    tmp_path, monkeypatch, mutate_replay_2, expected
):
    binding = _binding()
    perturbation = load_state_public_mapping(binding.model_spec).perturbation_axis[0]
    source = tmp_path / "source.h5ad"
    _h5ad(["cell_1", "cell_2"], [[0.0, 0.0], [0.0, 0.0]]).write_h5ad(source)
    frozen = tmp_path / "frozen.toml"
    frozen.write_text('[datasets]\nreplogle="source.h5ad"\n', encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("name: fixture\n", encoding="utf-8")
    store = ArtifactStore(tmp_path / "artifacts")
    fake = _SuccessfulParitySandbox(
        store,
        hashlib.sha256(source.read_bytes()).hexdigest(),
        binding.model_spec.gene_axis_digest,
        perturbation,
        mutate_replay_2=mutate_replay_2,
    )
    monkeypatch.setattr(
        "alphaapollo.domains.bio.runtime.state_parity.create_state_parity_sandbox",
        lambda *_args, **_kwargs: fake,
    )
    output = tmp_path / "output"
    report = run_state_parity(
        binding=binding,
        source_h5ad=source,
        frozen_toml=frozen,
        config_yaml=config,
        gpus=("0",),
        output_dir=output,
        artifact_store=store,
        context=ExecutionContext(session_id="test"),
        expected_perturbations=(perturbation,),
    )
    assert report.disposition == expected
    assert len(report.runs) == 3
    assert (output / "sandbox-receipt.json").is_file()
    assert (output / "sandbox-evidence.json").is_file()
    assert (output / "state-parity-report.json").is_file()
