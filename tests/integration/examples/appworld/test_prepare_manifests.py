"""Tests for deterministic AppWorld split preparation."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.software.appworld import prepare_manifests


def _payload(train_count: int = 90) -> dict[str, object]:
    def rows(split: str, count: int) -> list[dict[str, str]]:
        return [
            {
                "task_id": f"{split}-{index}",
                "question": f"Task {index}",
                "problem": f"Task {index}",
                "split": split,
            }
            for index in range(count)
        ]

    return {
        "appworld_version": "0.2.0.dev0",
        "splits": {
            "train": rows("train", train_count),
            "dev": rows("dev", 2),
            "test_normal": rows("test_normal", 3),
        },
    }


def test_prepare_writes_ordered_splits_and_checksums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _payload()
    monkeypatch.setattr(
        prepare_manifests.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout=json.dumps(payload), stderr=""
        ),
    )

    manifest_path = prepare_manifests.prepare(
        python_executable=Path(sys.executable),
        root=tmp_path,
        output=tmp_path / "prepared",
        seed=11,
    )

    manifest = json.loads(manifest_path.read_text())
    assert manifest["appworld_version"] == "0.2.0.dev0"
    assert manifest["seed"] == 11
    assert manifest["splits"]["train"]["count"] == 90
    train_path = manifest_path.parent / "train.jsonl"
    assert (
        manifest["splits"]["train"]["file_sha256"]
        == hashlib.sha256(train_path.read_bytes()).hexdigest()
    )
    first = json.loads(train_path.read_text().splitlines()[0])
    assert first == {
        "problem": "Task 0",
        "question": "Task 0",
        "split": "train",
        "task_id": "train-0",
    }


def test_public_problem_uses_task_id_to_disambiguate_variants() -> None:
    assert prepare_manifests._public_problem("abc_2", "Shared instruction") == (
        "[AppWorld task abc_2]\nShared instruction"
    )


def test_prepare_rejects_nonofficial_train_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        prepare_manifests.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout=json.dumps(_payload(train_count=89)), stderr=""
        ),
    )

    with pytest.raises(RuntimeError, match="must contain 90 tasks"):
        prepare_manifests.prepare(
            python_executable=Path(sys.executable),
            root=tmp_path,
            output=tmp_path / "prepared",
            seed=0,
        )


def test_prepare_preserves_virtualenv_python_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    python_link = tmp_path / "venv-python"
    python_link.symlink_to(sys.executable)
    invoked: list[str] = []

    def run(command, **_kwargs):  # noqa: ANN001, ANN202 - subprocess test seam
        invoked.extend(command)
        return SimpleNamespace(returncode=0, stdout=json.dumps(_payload()), stderr="")

    monkeypatch.setattr(prepare_manifests.subprocess, "run", run)

    prepare_manifests.prepare(
        python_executable=python_link,
        root=tmp_path,
        output=tmp_path / "prepared",
        seed=0,
    )

    assert invoked[0] == str(python_link.absolute())


def test_prepare_refuses_to_overwrite_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "prepared"
    output.mkdir()
    (output / "existing").write_text("keep")
    called = False

    def run(*args: object, **kwargs: object) -> object:
        nonlocal called
        called = True
        return object()

    monkeypatch.setattr(prepare_manifests.subprocess, "run", run)

    with pytest.raises(ValueError, match="absent or empty"):
        prepare_manifests.prepare(
            python_executable=Path(sys.executable), root=tmp_path, output=output, seed=0
        )
    assert called is False
