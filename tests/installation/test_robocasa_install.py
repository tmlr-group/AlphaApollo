"""Independent RoboCasa installer and source-verification contracts."""

import importlib.util
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
INSTALL = ROOT / "requirements/robotics-robocasa/install.sh"
SPEC = importlib.util.spec_from_file_location(
    "robocasa_verify", ROOT / "requirements/robotics-robocasa/verify.py"
)
assert SPEC is not None and SPEC.loader is not None
verify = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify)


def test_installer_help_needs_no_installed_runtime():
    result = subprocess.run(["bash", str(INSTALL), "--help"], text=True, capture_output=True)
    assert result.returncode == 0
    assert "RoboCasa365" in result.stdout
    assert "--assets" in result.stdout


def test_installer_forwards_build_inputs_without_the_libero_installer(tmp_path):
    bootstrap = tmp_path / "python"
    bootstrap.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
    bootstrap.chmod(0o755)
    result = subprocess.run(
        [
            "bash",
            str(INSTALL),
            "--python",
            str(bootstrap),
            "--root",
            "/data/robotics",
            "--assets",
            "/data/assets",
            "--mirror",
            "/data/robotics/builds/mirrors",
            "--base-image",
            "explicit-base:tag",
            "--env",
            "robocasa365",
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        str(ROOT / "alphaapollo/common/execution/robotics/containers.py"),
        "build",
        "--env",
        "robocasa",
        "--engine",
        "podman",
        "--root",
        "/data/robotics",
        "--assets",
        "/data/assets",
        "--mirror",
        "/data/robotics/builds/mirrors",
        "--base-image",
        "explicit-base:tag",
    ]


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--root"],
        ["--root", "/data/robotics", "--env", "libero"],
        ["--root", "/data/robotics", "--venv", "/data/venv"],
        ["--root", "/data/robotics", "--engine", "unknown"],
    ],
)
def test_installer_rejects_invalid_inputs_before_build(arguments):
    result = subprocess.run(["bash", str(INSTALL), *arguments], text=True, capture_output=True)
    assert result.returncode == 2
    assert "RoboCasa installer:" in result.stderr


def test_source_verifier_checks_harness_and_both_simulator_sources(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(verify, "_verify_checkout", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(verify.importlib.metadata, "version", lambda name: "installed")
    monkeypatch.setattr(verify.importlib, "import_module", lambda name: SimpleNamespace())
    assert verify.main() == 0
    assert [(args[0], args[1]) for args in calls] == [
        ("vla-evaluation-harness", verify.HARNESS_REVISION),
        ("robocasa", verify.ROBOCASA_REVISION),
        ("robosuite", verify.ROBOSUITE_REVISION),
    ]
    assert "Scene reset/step and policy execution were not exercised." in capsys.readouterr().out


def test_source_verifier_rejects_foreign_import(tmp_path, monkeypatch):
    from alphaapollo.common.execution.robotics import sources

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "setup.py").write_text("")
    monkeypatch.setattr(sources, "source", lambda name: checkout)
    monkeypatch.setattr(verify, "_git_head", lambda path: verify.ROBOCASA_REVISION)
    monkeypatch.setattr(
        verify.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="")
    )
    monkeypatch.setattr(
        verify.importlib,
        "import_module",
        lambda name: SimpleNamespace(__file__=str(tmp_path / "foreign/__init__.py")),
    )
    with pytest.raises(verify.VerificationError, match="official checkout"):
        verify._verify_checkout("robocasa", verify.ROBOCASA_REVISION, ("setup.py",))


def test_source_failure_does_not_report_readiness(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise verify.VerificationError("revision mismatch")

    monkeypatch.setattr(verify, "_verify_checkout", fail)
    assert verify.main() == 1
    output = capsys.readouterr()
    assert "revision mismatch" in output.err
    assert "passed" not in output.out
