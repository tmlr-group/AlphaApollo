"""Permission, population, native-token and immutable SFT handoff boundaries."""

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.integrations.hebe.training_export import (
    canonical,
    export_authorized_sft,
    read_authorized_sft,
    sha256,
)


@pytest.mark.parametrize(
    "failed_file", ["authorization.json", "capture.json", "batch.json", "manifest.json"]
)
@pytest.mark.parametrize("failure_type", [OSError, KeyboardInterrupt])
def test_interrupted_bundle_write_removes_only_its_new_output(
    tmp_path, monkeypatch, failed_file, failure_type
):
    from alphaapollo.integrations.hebe.training_export import _write_sft_export_bundle

    output = tmp_path / "bundle"
    original = Path.open

    class BrokenWriter:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.stream.close()

        def write(self, _data):
            self.stream.write(b"partial")
            raise failure_type("injected partial bundle write")

    def open_file(path, mode="r", *args, **kwargs):
        stream = original(path, mode, *args, **kwargs)
        return BrokenWriter(stream) if path.name == failed_file and mode == "xb" else stream

    monkeypatch.setattr(Path, "open", open_file)
    with pytest.raises(failure_type, match="partial bundle write"):
        _write_sft_export_bundle(
            output=output,
            permit_bytes=b"permit",
            capture_projection=b"capture",
            payload=b"batch",
            manifest={"schema": "fixture"},
        )
    assert not output.exists()


@pytest.mark.parametrize("failed_sync", range(1, 7))
def test_failed_bundle_sync_does_not_leave_an_incomplete_reservation(
    tmp_path, monkeypatch, failed_sync
):
    import alphaapollo.integrations.hebe.training_export as module

    output = tmp_path / "bundle"
    original = module.os.fsync
    calls = 0

    def sync(descriptor):
        nonlocal calls
        calls += 1
        if calls == failed_sync:
            raise OSError("injected bundle sync failure")
        return original(descriptor)

    monkeypatch.setattr(module.os, "fsync", sync)
    with pytest.raises(OSError, match="bundle sync failure"):
        module._write_sft_export_bundle(
            output=output,
            permit_bytes=b"permit",
            capture_projection=b"capture",
            payload=b"batch",
            manifest={"schema": "fixture"},
        )
    assert not output.exists()


def test_bundle_publication_preserves_frozen_bytes_and_occupied_output(tmp_path):
    import stat

    from alphaapollo.integrations.hebe.training_export import _write_sft_export_bundle

    output = tmp_path / "bundle"
    args = dict(
        output=output,
        permit_bytes=b"permit",
        capture_projection=b"capture",
        payload=b"batch",
        manifest={"schema": "fixture"},
    )
    _write_sft_export_bundle(**args)
    expected = {
        "authorization.json": b"permit",
        "capture.json": b"capture",
        "batch.json": b"batch",
        "manifest.json": canonical(args["manifest"]),
    }
    assert {p.name: p.read_bytes() for p in output.iterdir()} == expected
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o400 for p in output.iterdir())
    with pytest.raises(FileExistsError):
        _write_sft_export_bundle(**args)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == expected


def test_bundle_cleanup_preserves_files_not_created_by_this_call(tmp_path, monkeypatch):
    from alphaapollo.integrations.hebe.training_export import _write_sft_export_bundle

    output = tmp_path / "bundle"
    original = Path.open

    def open_file(path, mode="r", *args, **kwargs):
        if path.name == "capture.json" and mode == "xb":
            (output / "operator-note.txt").write_bytes(b"preserve this unrelated file")
            raise OSError("injected open failure")
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_file)
    with pytest.raises(OSError):
        _write_sft_export_bundle(
            output=output,
            permit_bytes=b"permit",
            capture_projection=b"capture",
            payload=b"batch",
            manifest={"schema": "fixture"},
        )
    assert {p.name: p.read_bytes() for p in output.iterdir()} == {
        "operator-note.txt": b"preserve this unrelated file"
    }


@pytest.fixture
def case(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers", reason="optional HF export profile")
    pytest.importorskip("alphahebe", reason="optional Hebe consumer")
    pytest.importorskip("alphadiana", reason="optional Diana training scorer")
    from alphahebe.integrations.bindings.huggingface import capture_checkpoint
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    AutoTokenizer, PreTrainedTokenizerFast = (
        transformers.AutoTokenizer,
        transformers.PreTrainedTokenizerFast,
    )

    backend = Tokenizer(
        WordLevel({"unk": 0, "user": 1, "red": 2, "assistant": 3, "blue": 4}, unk_token="unk")
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="unk",
        chat_template=(
            "{% for m in messages %}{{ m['role'] + ' ' + m['content'] + ' ' }}{% endfor %}assistant"
        ),
    )
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    model_root = tmp_path / "model"
    tokenizer.save_pretrained(model_root)
    (model_root / "config.json").write_text('{"model_type":"llama"}')
    (model_root / "model.safetensors").write_bytes(b"unit inventory only; not actual weights")
    checkpoint = capture_checkpoint(model_root)
    policy = checkpoint.policy
    request = {
        "model": policy.weights_digest,
        "messages": [{"role": "user", "content": "red"}],
        "tools": [],
        "sampling": {"temperature": 1.0},
    }
    row = {
        "task_id": "train",
        "agent_trajectory_schema_version": 1,
        "output_truncated": False,
        "termination_reason": "final",
        "final_text": "blue",
        "metadata": {"secret": "PRIVATE-MARKER"},
        "turns": [
            {
                "generation_request": request,
                "generation_response": {
                    "content": "blue",
                    "finish_reason": "stop",
                    "tool_calls": [],
                    "backend_metadata": {"secret": "PRIVATE-MARKER"},
                },
            }
        ],
    }
    call = {
        "request": request,
        "prompt_ids": [1, 2, 3],
        "response_ids": [4],
        "answer": "blue",
        "private": "PRIVATE-MARKER",
    }
    capture = {"policy": asdict(policy), "seed": 23, "temperature": 1.0, "calls": [call]}
    permit = {
        "schema": "alphaapollo.sft-export-authorization.v1",
        "authority": "unit fixture",
        "purpose": "unit test",
        "source_sha256": "",
        "capture_sha256": "",
        "permitted_use": ["offline-sft"],
        "task_ids": ["train"],
        "policy": asdict(policy),
        "labels": {"train": "red"},
        "label_provenance": "constructed independent test label",
    }

    def write(rows=None):
        source = (
            canonical(row) + b"\n" if rows is None else b"".join(canonical(r) + b"\n" for r in rows)
        )
        (tmp_path / "source.jsonl").write_bytes(source)
        (tmp_path / "capture.json").write_bytes(canonical(capture))
        permit["source_sha256"] = sha256(source)
        permit["capture_sha256"] = sha256(canonical(capture))
        (tmp_path / "permit.json").write_bytes(canonical(permit))

    def export():
        return export_authorized_sft(
            trajectories=tmp_path / "source.jsonl",
            capture=tmp_path / "capture.json",
            authorization=tmp_path / "permit.json",
            checkpoint=checkpoint,
            output=tmp_path / "export",
        )

    write()
    return SimpleNamespace(
        root=tmp_path,
        row=row,
        capture=capture,
        permit=permit,
        write=write,
        export=export,
        checkpoint=checkpoint,
    )


def test_native_projection_preserves_measured_failure_and_excludes_private_metadata(case):
    manifest = case.export()
    bundle = case.root / "export"
    assert all(b"PRIVATE-MARKER" not in p.read_bytes() for p in bundle.iterdir())
    batch = json.loads((bundle / "batch.json").read_bytes())
    sample = batch["source"]["samples"][0]
    assert sample["success"] is False and sample["reward"] == 0
    assert sample["turns"][0]["response_token_ids"] == [4]
    assert sample["turns"][0]["behavior_log_probs"] is None
    assert (
        read_authorized_sft(bundle, manifest_sha256=sha256((bundle / "manifest.json").read_bytes()))
        == manifest
    )
    with pytest.raises(FileExistsError):
        case.export()


@pytest.mark.parametrize(
    "mutation",
    [
        "permission",
        "population",
        "duplicate",
        "truncated",
        "model",
        "tools",
        "capture",
        "ambiguous",
        "answer",
    ],
)
def test_export_rejects_invalid_authority_or_native_evidence_before_publication(case, mutation):
    if mutation == "permission":
        case.permit["permitted_use"] = ["grpo"]
    if mutation == "population":
        case.permit["task_ids"] = ["missing"]
    if mutation == "truncated":
        case.row["output_truncated"] = True
    if mutation == "model":
        case.row["turns"][0]["generation_request"]["model"] = "other"
    if mutation == "tools":
        case.row["turns"][0]["generation_response"]["tool_calls"] = [{"name": "read"}]
    if mutation == "capture":
        case.capture["calls"][0]["response_ids"] = [2]
    if mutation == "ambiguous":
        case.capture["calls"] *= 2
    if mutation == "answer":
        case.row["final_text"] = "different"
    case.write([case.row, case.row] if mutation == "duplicate" else None)
    with pytest.raises(ValueError):
        case.export()
    assert not (case.root / "export").exists()


@pytest.mark.parametrize("mutation", ["source", "capture", "policy", "population", "duplicate"])
def test_invalid_export_inputs_fail_before_checkpoint_or_tokenizer(case, monkeypatch, mutation):
    from transformers import AutoTokenizer

    if mutation == "source":
        case.permit["source_sha256"] = "0" * 64
    elif mutation == "capture":
        case.permit["capture_sha256"] = "0" * 64
    elif mutation == "policy":
        case.permit["policy"]["weights_digest"] = "0" * 64
    elif mutation == "population":
        case.permit["task_ids"] = ["missing"]
        case.permit["labels"] = {"missing": "red"}
    else:
        case.write([case.row, case.row])
    (case.root / "permit.json").write_bytes(canonical(case.permit))

    def forbidden_load(*args, **kwargs):
        pytest.fail("invalid export inputs must be rejected before loading the checkpoint")

    monkeypatch.setattr(type(case.checkpoint), "verify", forbidden_load)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", forbidden_load)

    with pytest.raises(ValueError):
        case.export()

    assert not (case.root / "export").exists()


@pytest.mark.parametrize(
    "file", ["manifest.json", "authorization.json", "batch.json", "capture.json"]
)
def test_consumer_rejects_changed_frozen_bytes(case, file):
    case.export()
    bundle = case.root / "export"
    identity = sha256((bundle / "manifest.json").read_bytes())
    path = bundle / file
    path.chmod(0o600)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        read_authorized_sft(bundle, manifest_sha256=identity)


def test_changed_source_does_not_inherit_old_authorization(case):
    (case.root / "source.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="trajectory bytes changed"):
        case.export()
    assert not (case.root / "export").exists()


@pytest.fixture
def fixed(case):
    import importlib.util

    root = Path(__file__).resolve().parents[4]
    path = root / "examples/training_export/fixed_job.py"
    spec = importlib.util.spec_from_file_location("fixed_export_job", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest = case.export()
    job = case.root / "job"
    request = {
        "export": str(case.root / "export"),
        "manifest_sha256": sha256((case.root / "export/manifest.json").read_bytes()),
        "worker_sha256": sha256(path.read_bytes()),
        "training": {
            "checkpoint": asdict(case.checkpoint),
            "batch_path": str(case.root / "export/batch.json"),
            "batch_sha256": manifest["batch_sha256"],
            "output_dir": str(job / "training"),
            "total_steps": 2,
            "learning_rate": 0.001,
            "max_sequence_length": 64,
            "seed": 23,
            "lora": None,
        },
    }
    request_path = case.root / "request.json"
    request_path.write_bytes(canonical(request))
    return module, request_path, job


def test_failed_dispatch_keeps_reservation_and_cannot_relaunch(fixed, monkeypatch):
    module, request, job = fixed
    calls = []

    def fail(*a, **k):
        calls.append(1)
        raise OSError("constructed launch failure")

    monkeypatch.setattr(module.subprocess, "Popen", fail)
    with pytest.raises(OSError):
        module.submit(request, job)
    assert module.status(job)["state"] == "pending-or-uncertain"
    with pytest.raises(FileExistsError):
        module.submit(request, job)
    assert calls == [1]


def test_failed_worker_is_not_success_and_preserves_error(fixed, monkeypatch):
    module, request, job = fixed
    monkeypatch.setattr(module.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=123))
    module.submit(request, job)
    monkeypatch.setattr(module, "run_process_group", lambda *a, **k: SimpleNamespace(returncode=2))
    module.supervise(job)
    assert module.status(job)["state"] == "failed"
    assert "nonzero" in module.status(job)["error"]
    with pytest.raises(FileExistsError):
        module.supervise(job)
    assert module.recover(job)["cleanup"]["terminated_pids"] == []
    assert module.status(job)["state"] == "failed"


def test_reserved_request_tamper_is_rejected_without_training(fixed, monkeypatch):
    module, request, job = fixed
    monkeypatch.setattr(module.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=123))
    module.submit(request, job)
    stored = job / "request.json"
    stored.chmod(0o600)
    stored.write_bytes(stored.read_bytes() + b" ")
    with pytest.raises(ValueError, match="reserved request changed"):
        module.status(job)
    with pytest.raises(ValueError, match="one-shot launch"):
        module.train(job)


@pytest.mark.parametrize(
    "field,value",
    [("total_steps", True), ("total_steps", 3), ("seed", 24), ("output_dir", "/tmp/outside")],
)
def test_fixed_controls_are_consumed_or_rejected_before_reservation(fixed, field, value):
    module, request, job = fixed
    data = json.loads(request.read_bytes())
    data["training"][field] = value
    request.write_bytes(canonical(data))
    with pytest.raises(ValueError):
        module.submit(request, job)
    assert not job.exists()


def test_public_train_without_owned_launch_never_imports_trainer(fixed, monkeypatch):
    module, request, job = fixed
    monkeypatch.setattr(module.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=123))
    module.submit(request, job)
    with pytest.raises(ValueError, match="one-shot launch"):
        module.train(job)
    module._write(
        job,
        "worker.json",
        {
            "launch_id": "a" * 32,
            "pid": 1,
            "created": 1,
            "supervisor_pid": 2,
            "supervisor_created": 1,
        },
    )
    with pytest.raises(ValueError, match="not the supervisor"):
        module.train(job, "a" * 32)
    assert not (job / "training").exists()
    assert not (job / "worker-claimed.json").exists()


def test_worker_launch_can_be_claimed_only_once(fixed):
    module, _, job = fixed
    job.mkdir(mode=0o700)
    process = module.psutil.Process()
    parent = process.parent()
    module._write(
        job,
        "worker.json",
        {
            "launch_id": "a" * 32,
            "pid": process.pid,
            "created": process.create_time(),
            "supervisor_pid": parent.pid,
            "supervisor_created": parent.create_time(),
        },
    )
    with module.FileLease.acquire(job / "owner.lock"):
        module._claim_worker(job, "a" * 32)
        with pytest.raises(FileExistsError):
            module._claim_worker(job, "a" * 32)


def test_cleanup_failure_cannot_publish_success(fixed, monkeypatch):
    module, request, job = fixed
    monkeypatch.setattr(module.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=123))
    module.submit(request, job)
    monkeypatch.setattr(module, "run_process_group", lambda *a, **k: SimpleNamespace(returncode=2))

    def fail(*a, **k):
        raise RuntimeError("constructed cleanup failure")

    monkeypatch.setattr(module, "cleanup_processes", fail)
    module.supervise(job)
    result = module.status(job)
    assert result["state"] == "cleanup-failed"
    assert "cleanup failure" in result["cleanup_error"]


def test_bound_validation_failure_retains_failure_receipt(fixed, monkeypatch):
    module, request, job = fixed
    monkeypatch.setattr(module.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=123))
    module.submit(request, job)
    path = job / "request.json"
    path.chmod(0o600)
    path.write_bytes(path.read_bytes() + b" ")
    module.supervise(job)
    result = json.loads((job / "result.json").read_bytes())
    assert result["state"] == "failed" and "reserved request changed" in result["error"]
    assert not (job / "training").exists()


def test_structurally_invalid_native_projection_is_rejected_even_with_new_manifest_hash(case):
    case.export()
    bundle = case.root / "export"
    capture = json.loads((bundle / "capture.json").read_bytes())
    capture["calls"][0]["response_ids"] = [2]
    path = bundle / "capture.json"
    path.chmod(0o600)
    path.write_bytes(canonical(capture))
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    manifest["capture_sha256"] = sha256(path.read_bytes())
    path = bundle / "manifest.json"
    path.chmod(0o600)
    path.write_bytes(canonical(manifest))
    with pytest.raises(ValueError, match="tokens disagree"):
        read_authorized_sft(bundle, manifest_sha256=sha256(path.read_bytes()))
