"""Contract tests for the repository and Robotics installation entry points."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DISPATCHER = REPOSITORY_ROOT / "requirements" / "install.sh"
ROBOTICS_INSTALLER = REPOSITORY_ROOT / "requirements" / "robotics" / "install.sh"


def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ("bash", str(DISPATCHER), *arguments),
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("script", [DISPATCHER, ROBOTICS_INSTALLER])
def test_installers_have_valid_bash_syntax(script: Path) -> None:
    completed = subprocess.run(("bash", "-n", str(script)), capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_dispatcher_requires_a_domain_before_any_domain_installation() -> None:
    completed = _run()
    assert completed.returncode == 2
    assert "a domain is required" in completed.stderr


def test_dispatcher_rejects_an_unknown_domain() -> None:
    completed = _run("math")
    assert completed.returncode == 2
    assert "unsupported domain 'math'" in completed.stderr


def test_dispatcher_forwards_robotics_help() -> None:
    completed = _run("robotics", "--help")
    assert completed.returncode == 0
    assert "--env libero" in completed.stdout
    assert "OpenPI JAX/CUDA server" in completed.stdout


def test_robotics_installer_requires_an_explicit_environment() -> None:
    completed = _run("robotics", "--skip-verify")
    assert completed.returncode == 2
    assert "--env is required" in completed.stderr


@pytest.mark.parametrize("environment", ["robocasa", "all", "unknown"])
def test_robotics_installer_rejects_unsupported_environments_before_host_checks(
    environment: str,
) -> None:
    completed = _run("robotics", "--env", environment)
    assert completed.returncode == 2
    assert f"unsupported Robotics environment '{environment}'" in completed.stderr
    assert "Linux only" not in completed.stderr


def test_robotics_installer_rejects_unknown_options() -> None:
    completed = _run("robotics", "--env", "libero", "--download-datasets")
    assert completed.returncode == 2
    assert "unknown option '--download-datasets'" in completed.stderr


def test_robotics_installer_preserves_an_unowned_existing_directory(tmp_path: Path) -> None:
    environment = tmp_path / "existing environment"
    environment.mkdir()
    sentinel = environment / "keep.txt"
    sentinel.write_text("owned by the caller\n", encoding="utf-8")

    completed = _run("robotics", "--env", "libero", "--venv", str(environment))

    assert completed.returncode == 2
    assert "refusing to overwrite it" in completed.stderr
    assert sentinel.read_text(encoding="utf-8") == "owned by the caller\n"
