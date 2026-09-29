"""Unit tests for the dependency-light Robotics verification boundary."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

VERIFY_PATH = Path(__file__).resolve().parents[2] / "requirements" / "robotics" / "verify.py"
SPEC = importlib.util.spec_from_file_location("alphaapollo_robotics_verify", VERIFY_PATH)
assert SPEC is not None and SPEC.loader is not None
verify = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify)

ROBOCASA_SPEC = importlib.util.spec_from_file_location(
    "robocasa_verify", VERIFY_PATH.parents[1] / "robotics-robocasa/verify.py"
)
assert ROBOCASA_SPEC is not None and ROBOCASA_SPEC.loader is not None
robocasa_verify = importlib.util.module_from_spec(ROBOCASA_SPEC)
ROBOCASA_SPEC.loader.exec_module(robocasa_verify)


def test_distribution_versions_accept_the_cpu_torch_local_version() -> None:
    actual = {"numpy": "1.26.4", "torch": "2.5.1+cpu"}
    assert (
        verify.verify_distribution_versions(
            expected={"numpy": "1.26.4", "torch": "2.5.1+cpu"},
            version_reader=actual.__getitem__,
        )
        == actual
    )


def test_distribution_versions_reject_a_rocm_torch_local_version() -> None:
    with pytest.raises(
        verify.VerificationError,
        match=r"must be 2\.5\.1\+cpu, found 2\.5\.1\+rocm6\.2",
    ):
        verify.verify_distribution_versions(
            expected={"torch": "2.5.1+cpu"},
            version_reader=lambda name: "2.5.1+rocm6.2",
        )


@pytest.mark.parametrize(
    ("cuda", "hip", "runtime"),
    [("12.4", None, "CUDA"), (None, "6.2", "ROCm")],
)
def test_cpu_torch_runtime_rejects_accelerator_builds(
    cuda: str | None,
    hip: str | None,
    runtime: str,
) -> None:
    torch_module = SimpleNamespace(version=SimpleNamespace(cuda=cuda, hip=hip))
    with pytest.raises(verify.VerificationError, match=runtime):
        verify.verify_cpu_torch_runtime(torch_module)


def test_cpu_torch_runtime_accepts_no_accelerator_runtime() -> None:
    torch_module = SimpleNamespace(version=SimpleNamespace(cuda=None, hip=None))
    verify.verify_cpu_torch_runtime(torch_module)


def test_distribution_versions_reject_drift() -> None:
    with pytest.raises(verify.VerificationError, match="must be 1.26.4, found 2.0.0"):
        verify.verify_distribution_versions(
            expected={"numpy": "1.26.4"},
            version_reader=lambda name: "2.0.0",
        )


def test_robotics_lock_includes_the_camera_utils_dependency() -> None:
    import tomllib

    directory = VERIFY_PATH.parent
    manifest = tomllib.loads((directory / "pyproject.toml").read_text())
    lock = tomllib.loads((directory / "uv.lock").read_text())
    version = verify.EXACT_DISTRIBUTIONS["h5py"]
    assert f"h5py=={version}" in manifest["project"]["dependencies"]
    packages = {package["name"]: package for package in lock["package"]}
    assert packages["h5py"]["version"] == version
    assert {"name": "h5py"} in packages["alphaapollo-robotics-environment"]["dependencies"]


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


def test_libero_config_is_environment_local(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repository = tmp_path / "repository"
    venv = tmp_path / "venv"
    expected = verify.expected_libero_config(repository, venv)
    for path in expected.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    config_root = venv / "libero"
    config_root.mkdir(parents=True, exist_ok=True)
    (config_root / "config.yaml").write_text(
        json.dumps(expected, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("LIBERO_CONFIG_PATH", raising=False)

    assert verify.verify_libero_config(repository, venv) == config_root / "config.yaml"


def test_libero_config_rejects_a_home_or_foreign_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path / "foreign"))
    with pytest.raises(verify.VerificationError, match="LIBERO_CONFIG_PATH must be"):
        verify.verify_libero_config(tmp_path / "repository", tmp_path / "venv")


def test_libero_source_registration_is_owned_by_the_environment(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    venv = tmp_path / "venv"
    purelib = venv / "lib" / "python3.11" / "site-packages"
    purelib.mkdir(parents=True)
    registration = purelib / "alphaapollo_libero_source.pth"
    registration.write_text(
        f"{(repository / 'third_party' / 'libero').resolve()}\n",
        encoding="utf-8",
    )

    assert verify.verify_libero_source_registration(repository, venv, purelib) == registration


def test_libero_source_registration_rejects_foreign_site_packages(tmp_path: Path) -> None:
    foreign = tmp_path / "foreign" / "site-packages"
    foreign.mkdir(parents=True)
    with pytest.raises(verify.VerificationError, match="site-packages must be inside"):
        verify.verify_libero_source_registration(
            tmp_path / "repository",
            tmp_path / "venv",
            foreign,
        )


def test_robosuite_private_macros_match_the_locked_installation(tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    purelib = venv / "lib" / "python3.11" / "site-packages"
    robosuite = purelib / "robosuite"
    robosuite.mkdir(parents=True)
    contents = b'FILE_LOGGING_LEVEL = "DEBUG"\n'
    (robosuite / "macros.py").write_bytes(contents)
    private = robosuite / "macros_private.py"
    private.write_bytes(contents)

    assert verify.verify_robosuite_private_macros(venv, purelib) == private


def test_robosuite_private_macros_reject_missing_or_drifted_copy(tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    purelib = venv / "lib" / "python3.11" / "site-packages"
    robosuite = purelib / "robosuite"
    robosuite.mkdir(parents=True)
    (robosuite / "macros.py").write_text("locked\n", encoding="utf-8")
    private = robosuite / "macros_private.py"

    with pytest.raises(verify.VerificationError, match="must be a regular file"):
        verify.verify_robosuite_private_macros(venv, purelib)

    private.write_text("drifted\n", encoding="utf-8")
    with pytest.raises(verify.VerificationError, match="must match the locked installation"):
        verify.verify_robosuite_private_macros(venv, purelib)


def test_robosuite_private_macros_reject_foreign_site_packages(tmp_path: Path) -> None:
    foreign = tmp_path / "foreign" / "site-packages"
    foreign.mkdir(parents=True)
    with pytest.raises(verify.VerificationError, match="site-packages must be inside"):
        verify.verify_robosuite_private_macros(tmp_path / "venv", foreign)


def test_robosuite_private_macros_reject_a_symlink(tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    purelib = venv / "lib" / "python3.11" / "site-packages"
    robosuite = purelib / "robosuite"
    robosuite.mkdir(parents=True)
    public = robosuite / "macros.py"
    public.write_text("locked\n", encoding="utf-8")
    (robosuite / "macros_private.py").symlink_to(public)

    with pytest.raises(verify.VerificationError, match="must be a regular file"):
        verify.verify_robosuite_private_macros(venv, purelib)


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


def test_robocasa_source_verifier_checks_harness_and_both_simulator_sources(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        robocasa_verify, "_verify_checkout", lambda *args, **kwargs: calls.append(args)
    )
    monkeypatch.setattr(robocasa_verify.importlib.metadata, "version", lambda name: "installed")
    monkeypatch.setattr(robocasa_verify.importlib, "import_module", lambda name: SimpleNamespace())
    assert robocasa_verify.main() == 0
    assert [(args[0], args[1]) for args in calls] == [
        ("vla-evaluation-harness", robocasa_verify.HARNESS_REVISION),
        ("robocasa", robocasa_verify.ROBOCASA_REVISION),
        ("robosuite", robocasa_verify.ROBOSUITE_REVISION),
    ]
    assert "Scene reset/step and policy execution were not exercised." in capsys.readouterr().out


def test_robocasa_source_verifier_rejects_foreign_import(tmp_path, monkeypatch):
    from alphaapollo.common.execution.robotics import sources

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "setup.py").write_text("")
    monkeypatch.setattr(sources, "source", lambda name: checkout)
    monkeypatch.setattr(
        robocasa_verify, "_git_head", lambda path: robocasa_verify.ROBOCASA_REVISION
    )
    monkeypatch.setattr(
        robocasa_verify.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="")
    )
    monkeypatch.setattr(
        robocasa_verify.importlib,
        "import_module",
        lambda name: SimpleNamespace(__file__=str(tmp_path / "foreign/__init__.py")),
    )
    with pytest.raises(robocasa_verify.VerificationError, match="official checkout"):
        robocasa_verify._verify_checkout(
            "robocasa", robocasa_verify.ROBOCASA_REVISION, ("setup.py",)
        )


def test_robocasa_source_failure_does_not_report_readiness(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise robocasa_verify.VerificationError("revision mismatch")

    monkeypatch.setattr(robocasa_verify, "_verify_checkout", fail)
    assert robocasa_verify.main() == 1
    output = capsys.readouterr()
    assert "revision mismatch" in output.err
    assert "passed" not in output.out
