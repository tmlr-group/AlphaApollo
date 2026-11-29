"""Resident ownership, failure isolation and truthful evidence without GPU/Podman."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from alphacore.execution.tools.schemas import ToolCallRecord
from pydantic import ValidationError

from alphaapollo.domains.bio.tools.sandbox import BioSandboxToolBinding, BioToolSandbox
from alphaapollo.domains.bio.tools.state_runtime import (
    ResidentStateRuntime,
    StateExecutionSettings,
)
from alphaapollo.domains.bio.tools.vc import StateOperationResult
from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.tool_execution.sandbox.base import VC_SANDBOX_PROFILE

_IMAGE = "localhost/state@sha256:" + "a" * 64


class Backend:
    image_digest = "sha256:" + "a" * 64

    def __init__(self):
        self.files = {}
        self.releases, self.starts, self.calls = 0, 0, 0
        self.timeouts = []
        self.manifest = {
            "version": "state-resident-v1",
            "mode": "resident",
            "checkpoint_sha256": "b" * 64,
            "model_spec_digest": "c" * 64,
            "tool_contract_version": "1",
            "dtype": "float32",
            "tf32": False,
            "cpu_threads": 1,
            "gpu_memory_limit_gib": 12,
            "min_free_gib": 12,
            "prediction_cache": False,
            "state_max_inflight": 1,
            "torch_version": "test",
        }
        self.fail, self.bad_identity = False, False

    def exec_argv(self, argv):
        if "start" in argv:
            self.starts += 1
            return ToolCallRecord(tool_id="fake", stdout=json.dumps(self.manifest))
        return self.exec_argv_with_timeout(argv, timeout_seconds=1800)

    def exec_argv_with_timeout(self, argv, *, timeout_seconds):
        self.timeouts.append(timeout_seconds)
        if argv[0] == "rm":
            self.files.clear()
        elif argv[0] == "sha256sum":
            return ToolCallRecord(
                tool_id="fake", stdout=hashlib.sha256(self.files[argv[1]]).hexdigest()
            )
        elif "run" in argv:
            self.calls += 1
            if self.fail:
                return ToolCallRecord(tool_id="fake", exit_code=124)
            request = json.loads(self.files["/workspace/request.json"])
            self.files["/workspace/result.json"] = json.dumps(
                {
                    "schema_version": 1,
                    "tool_id": "state_predict",
                    "call_id": request["call_id"],
                    "status": "ok",
                    "outputs": [],
                    "data": {
                        "effects": {},
                        "effect_semantics": "test",
                        "calibration": "uncalibrated",
                        "model_spec_digest": "c" * 64,
                        "tool_contract_version": "1",
                    },
                }
            ).encode()
        return ToolCallRecord(tool_id="fake")

    def copy_in(self, source, destination):
        from pathlib import Path

        self.files[destination] = Path(source).read_bytes()

    def copy_out(self, source, destination, *, timeout_seconds=None):
        from pathlib import Path

        Path(destination).write_bytes(self.files[source])

    def exec_file_argv(self, argv, *, stdin_path=None, stdout_path=None, timeout_seconds=None):
        path = argv[argv.index("--path") + 1]
        if stdin_path is not None:
            self.copy_in(stdin_path, path)
        else:
            self.copy_out(path, stdout_path)

    def release(self):
        self.releases += 1


class Manager:
    def __init__(self, backend):
        self.backend, self.acquires = backend, 0

    def acquire(self, **kwargs):
        self.acquires += 1
        return self.backend


def setup_runtime():
    backend = Backend()
    manager = Manager(backend)
    runtime = ResidentStateRuntime(
        profile=VC_SANDBOX_PROFILE.with_overrides(image=_IMAGE, gpus=("5",)),
        checkpoint_sha256="b" * 64,
        model_spec_digest="c" * 64,
        settings=StateExecutionSettings(mode="resident"),
        manager=manager,
    )
    return runtime, backend, manager


def sandbox(runtime, store):
    binding = BioSandboxToolBinding(
        tool_id="state_predict",
        image=_IMAGE,
        entrypoint=("python", "native", "{request}", "{result}"),
        inputs={},
        outputs={},
        result_model=StateOperationResult,
        profile=runtime.profile,
        gpus=("5",),
    )
    return BioToolSandbox(binding, artifact_store=store, state_runtime=runtime)


def test_concurrent_episodes_reuse_one_worker_with_fresh_results_and_evidence(tmp_path):
    runtime, backend, manager = setup_runtime()
    with runtime:
        runtime.start()
        store = ArtifactStore(tmp_path / "artifacts")
        tool = sandbox(runtime, store)

        def call(index):
            return tool.execute(
                request=ToolRequest(tool_id="state_predict", call_id=str(index), arguments={}),
                context=ExecutionContext(session_id="episode-" + str(index)),
                input_artifacts={},
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(call, range(12)))
        assert manager.acquires == backend.starts == 1
        assert backend.calls == 12 and backend.releases == 0
        assert backend.files == {}
        for index, response in enumerate(results):
            assert response.exit_code == 0
            evidence = json.loads(store.get(response.artifacts[0]))
            assert evidence["provenance"]["session_id"] == "episode-" + str(index)
            assert evidence["provenance"]["backend_revision"] == runtime.manifest_digest
            assert evidence["sandbox_receipt"]["policy_digest"].startswith("sha256:")
    assert backend.releases == 1


def test_timeout_discards_worker_and_never_replays_stale_output(tmp_path):
    runtime, backend, _ = setup_runtime()
    with runtime:
        tool = sandbox(runtime, ArtifactStore(tmp_path / "artifacts"))
        request = ToolRequest(tool_id="state_predict", call_id="first", arguments={})
        context = ExecutionContext(session_id="episode")
        assert tool.execute(request=request, context=context, input_artifacts={}).exit_code == 0
        backend.fail = True
        failed = tool.execute(request=request, context=context, input_artifacts={})
        assert failed.exit_code != 0 and not failed.artifacts
        backend.fail = False
        assert tool.execute(request=request, context=context, input_artifacts={}).exit_code != 0
        assert backend.calls == 2
    assert backend.releases == 1


def test_failed_lease_releases_only_once_and_preserves_the_operation_error(monkeypatch):
    runtime, backend, _ = setup_runtime()
    runtime.start()

    def temporarily_denied():
        backend.releases += 1
        if backend.releases == 1:
            raise PermissionError("cleanup denied")

    monkeypatch.setattr(backend, "release", temporarily_denied)
    with pytest.raises(RuntimeError, match="operation failed"):
        with runtime.lease(2.5):
            raise RuntimeError("operation failed")
    assert backend.releases == 1
    runtime.close()
    runtime.close()
    assert backend.releases == 2


def test_readiness_rejects_identity_and_configuration_changes():
    runtime, backend, _ = setup_runtime()
    backend.manifest["model_spec_digest"] = "d" * 64
    with pytest.raises(ValueError, match="readiness"):
        runtime.start()
    assert backend.releases == 1


@pytest.mark.parametrize(
    "settings",
    [
        {"mode": "batch"},
        {"mode": "resident", "min_free_gib": 0},
        {"mode": "resident", "gpu_memory_limit_gib": True},
        {"unknown": 1},
    ],
)
def test_settings_fail_before_execution(settings):
    with pytest.raises(ValidationError):
        StateExecutionSettings.model_validate(settings)


def test_lease_honors_call_timeout_and_close_is_idempotent():
    runtime, backend, _ = setup_runtime()
    runtime.start()
    with runtime.lease(2.5) as lease:
        lease.exec_argv(["mkdir", "-p", "/workspace/inputs"])
    assert backend.timeouts == [2.5, 2.5, 2.5]
    runtime.close()
    runtime.close()
    assert backend.releases == 1


def test_runtime_refuses_network_profile_before_acquisition():
    runtime, _, manager = setup_runtime()
    with pytest.raises(ValueError, match="hardened"):
        ResidentStateRuntime(
            profile=replace(runtime.profile, network=True),
            checkpoint_sha256="b" * 64,
            model_spec_digest="c" * 64,
            settings=runtime.settings,
            manager=manager,
        )
    assert manager.acquires == 0


def test_cached_loader_preserves_baked_kwargs_when_state_constructor_mutates_them(
    tmp_path, monkeypatch
):
    import pickle
    import sys
    from copy import deepcopy
    from types import SimpleNamespace

    import yaml

    from alphaapollo.domains.bio.tools import state_operation
    from alphaapollo.domains.bio.tools.state_worker import StateEngine

    class Model:
        cell_sentence_len, confidence_token, use_batch_token = 64, None, False

        @classmethod
        def load_from_checkpoint(cls, path, **kwargs):
            kwargs["transformer_backbone_kwargs"]["n_positions"] = 64
            return cls()

        def eval(self):
            return self

        def to(self, device):
            return self

        def requires_grad_(self, value):
            pass

        def predict_step(self, *args, **kwargs):
            return {}

    cuda = SimpleNamespace(
        device_count=lambda: 1,
        mem_get_info=lambda: (40 * 1024**3, 40 * 1024**3),
        set_per_process_memory_fraction=lambda _: None,
    )
    torch = SimpleNamespace(
        cuda=cuda,
        set_num_threads=lambda _: None,
        manual_seed=lambda _: None,
        __version__="test",
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
            cudnn=SimpleNamespace(allow_tf32=True),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "state_operation", state_operation)
    monkeypatch.setitem(
        sys.modules,
        "state.tx.models.state_transition",
        SimpleNamespace(StateTransitionPerturbationModel=Model),
    )
    config = {
        "training": {"train_seed": 42},
        "model": {"kwargs": {"hidden_dim": 328, "transformer_backbone_kwargs": {"n_embd": 328}}},
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    dims = {key: 2000 for key in ("input_dim", "gene_dim", "hvg_dim", "output_dim", "pert_dim")}
    (tmp_path / "var_dims.pkl").write_bytes(pickle.dumps(dims))
    monkeypatch.setattr(state_operation, "_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(
        state_operation,
        "verify_state_image_identity",
        lambda **_: {
            "model_spec": {"checkpoint_sha256": "b" * 64},
            "model_spec_digest": "c" * 64,
            "tool_contract_version": "1",
        },
    )
    engine = StateEngine("resident", 12, 12)
    original_kwargs = {**dims, **config["model"]["kwargs"], "weights_only": False}
    assert (
        Model.load_from_checkpoint(state_operation._CHECKPOINT, **deepcopy(original_kwargs))
        is engine.model
    )
    assert "n_positions" not in original_kwargs["transformer_backbone_kwargs"]
    original_kwargs["hidden_dim"] = 999
    with pytest.raises(ValueError, match="change the resident model"):
        Model.load_from_checkpoint(state_operation._CHECKPOINT, **original_kwargs)


def test_resident_download_preserves_binary_when_exec_stdout_is_truncated(tmp_path):
    """Podman can exit zero before its exec stdout stream drains."""
    from pathlib import Path

    from alphaapollo.domains.bio.tools.state_runtime import _StateLease

    payload = bytes(range(256)) * 16384

    class Backend:
        def exec_file_argv(self, argv, *, stdout_path, timeout_seconds):
            Path(stdout_path).write_bytes(payload[:237568])

        def copy_out(self, source, destination, *, timeout_seconds=None):
            Path(destination).write_bytes(payload)

    destination = tmp_path / "matrix.h5ad"
    _StateLease(Backend(), 900).copy_out(
        "/workspace/outputs/state-predicted.h5ad", str(destination)
    )
    assert destination.read_bytes() == payload
