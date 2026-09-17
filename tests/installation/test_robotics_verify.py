"""Unit tests for the dependency-light Robotics verification boundary."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

VERIFY_PATH = Path(__file__).resolve().parents[2] / "requirements" / "robotics" / "verify.py"

SPEC = importlib.util.spec_from_file_location("alphaapollo_robotics_verify", VERIFY_PATH)

assert SPEC is not None and SPEC.loader is not None

verify = importlib.util.module_from_spec(SPEC)

SPEC.loader.exec_module(verify)


@pytest.mark.parametrize("benchmark", ["libero", "liberopro"])
def test_container_recipe_includes_the_camera_utils_dependency(benchmark) -> None:
    from alphaapollo.common.execution.robotics import containers

    recipe, _ = containers.render(
        containers.project() / "third_party/vla-evaluation-harness", benchmark
    )
    assert "h5py" in recipe


def test_camera_utils_import_failure_prevents_readiness(monkeypatch) -> None:
    def missing(name):
        if name == "robosuite":
            return SimpleNamespace(__file__="/constructed/robosuite/__init__.py")
        assert name == "robosuite.utils.camera_utils"
        raise ModuleNotFoundError("No module named 'h5py'", name="h5py")

    monkeypatch.setattr(verify.importlib, "import_module", missing)
    with pytest.raises(ModuleNotFoundError, match="h5py"):
        verify.verify_camera_utils()


def test_module_origin_rejects_a_foreign_package(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pinned = tmp_path / "pinned"
    foreign = tmp_path / "foreign" / "package.py"
    foreign.parent.mkdir()
    foreign.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        verify.importlib,
        "import_module",
        lambda name: SimpleNamespace(__file__=str(foreign)),
    )

    with pytest.raises(verify.VerificationError, match="outside pinned source"):
        verify.require_module_origin("foreign", pinned)


class _Backend:
    def __init__(self, *, fail_execute: bool = False) -> None:
        self.calls: list[str] = []
        self.fail_execute = fail_execute
        self.observation = SimpleNamespace(artifact_refs=("reset-image",))

    def reset(self, task: Any, context: Any) -> Any:
        self.calls.append("reset")
        return SimpleNamespace(observation=self.observation)

    def observe(self) -> Any:
        self.calls.append("observe")
        return self.observation

    def execute(self, action: Any) -> Any:
        self.calls.append("execute")
        if self.fail_execute:
            raise RuntimeError("native step failed")
        observation = SimpleNamespace(artifact_refs=("step-image",))
        return SimpleNamespace(steps_used=1, observation=observation)

    def close(self) -> None:
        self.calls.append("close")


def test_backend_smoke_orders_reset_observe_step_and_close() -> None:
    backend = _Backend()
    verify.exercise_backend(backend, object(), object(), object())
    assert backend.calls == ["reset", "observe", "execute", "close"]


def test_backend_smoke_closes_after_a_step_failure() -> None:
    backend = _Backend(fail_execute=True)
    with pytest.raises(RuntimeError, match="native step failed"):
        verify.exercise_backend(backend, object(), object(), object())
    assert backend.calls == ["reset", "observe", "execute", "close"]


def test_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Container identity is checked without a host venv marker or CPU Torch pin."""
    from alphaapollo.common.execution.robotics import sources

    calls = []
    checkout = tmp_path / "libero"
    monkeypatch.setattr(sources, "source", lambda name: checkout)
    monkeypatch.setattr(
        verify, "verify_source_checkout", lambda path, revision: calls.append((path, revision))
    )
    monkeypatch.setattr(verify, "require_module_origin", lambda name, root: root / "__init__.py")
    monkeypatch.setattr(verify.importlib.metadata, "version", lambda name: "image-version")
    monkeypatch.setattr(verify, "run_libero_smoke", lambda: calls.append("real-smoke-call"))
    monkeypatch.setattr(verify, "configure", lambda source: None)
    monkeypatch.setattr(verify, "verify_camera_utils", lambda: tmp_path / "camera_utils.py")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path / "config"))
    report = verify.verify_environment()
    assert calls == [(checkout, verify.LIBERO_REVISION), "real-smoke-call"]
    assert report["versions"]["torch"] == "image-version"
    assert report["versions"]["h5py"] == "image-version"
    assert report["camera_utils"] == str(tmp_path / "camera_utils.py")
    assert report["policy_evaluated"] is False
    assert report["formal_certification"] is False


def test_temporary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from alphaapollo.common.execution.robotics import sources

    monkeypatch.setattr(sources, "source", lambda name: tmp_path)
    monkeypatch.setattr(verify, "verify_source_checkout", lambda *args: None)
    monkeypatch.setattr(verify, "require_module_origin", lambda *args: tmp_path)
    monkeypatch.delenv("TMPDIR", raising=False)
    with pytest.raises(verify.VerificationError, match="TMPDIR"):
        verify.verify_environment()


def test_empty() -> None:
    backend = _Backend()
    backend.observation.artifact_refs = ()
    with pytest.raises(verify.VerificationError, match="no camera artifacts"):
        verify.exercise_backend(backend, object(), object(), object())
    assert backend.calls[-1] == "close"


def test_uninitialized(tmp_path: Path) -> None:
    with pytest.raises(verify.VerificationError, match="not initialized"):
        verify.verify_source_checkout(tmp_path, verify.LIBERO_REVISION)


@pytest.fixture
def configured(tmp_path):
    checkout = tmp_path / "source"
    resources = {}
    for key, name in (
        ("bddl_files", "bddl_files"),
        ("init_states", "init_files"),
        ("assets", "assets"),
    ):
        directory = checkout / "libero" / "libero" / name
        directory.mkdir(parents=True)
        resources[key] = str(directory)
    folder = tmp_path / ".libero"
    folder.mkdir()
    import json

    (folder / "config.yaml").write_text(json.dumps(resources))
    return checkout, folder


def test_default(configured, tmp_path, monkeypatch):
    checkout, folder = configured
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LIBERO_CONFIG_PATH", raising=False)
    assert verify.configure(checkout) == folder / "config.yaml"
    assert "LIBERO_CONFIG_PATH" not in verify.os.environ


def test_override(configured, monkeypatch):
    checkout, folder = configured
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(folder))
    assert verify.configure(checkout) == folder / "config.yaml"


def test_foreign(configured, tmp_path, monkeypatch):
    checkout, folder = configured
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(folder))
    with pytest.raises(verify.VerificationError, match="pinned source"):
        verify.configure(tmp_path / "foreign")


def test_absent(tmp_path, monkeypatch):
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path / "missing"))
    with pytest.raises(verify.VerificationError, match="config is missing"):
        verify.configure(tmp_path)
    assert not (tmp_path / "missing").exists()
