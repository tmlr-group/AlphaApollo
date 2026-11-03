"""Contracts for the harness-only Robotics installation entry point."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DISPATCHER = ROOT / "requirements/install.sh"
INSTALLER = ROOT / "requirements/robotics/install.sh"


def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ("bash", str(DISPATCHER), *arguments),
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def test_environments_extra_declares_the_planner_image_decoder() -> None:
    tomllib = pytest.importorskip("tomllib")
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "pillow>=10" in metadata["project"]["optional-dependencies"]["environments"]


@pytest.mark.parametrize("script", [DISPATCHER, INSTALLER])
def test_installers_have_valid_bash_syntax(script: Path) -> None:
    completed = subprocess.run(("bash", "-n", str(script)), capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_dispatcher_requires_a_domain() -> None:
    completed = _run()
    assert completed.returncode == 2
    assert "a domain is required" in completed.stderr


def test_dispatcher_forwards_harness_help() -> None:
    completed = _run("robotics", "--help")
    assert completed.returncode == 0
    assert "--env ENV" in completed.stdout
    assert "host installs no LIBERO" in completed.stdout


@pytest.mark.parametrize(
    "arguments",
    [
        (),
        ("--env",),
        ("--env", "libero"),
        ("--root", "/data/robotics"),
        ("--env", "unknown", "--root", "/data/robotics"),
        ("--env", "libero", "--root", "/data/robotics", "--engine", "unknown"),
        ("--env", "libero", "--root", "/data/robotics", "--venv", "/data/venv"),
    ],
)
def test_installer_rejects_invalid_inputs_before_build(arguments: tuple[str, ...]) -> None:
    completed = _run("robotics", *arguments)
    assert completed.returncode == 2
    assert "Robotics installer:" in completed.stderr


def _bootstrap(tmp_path: Path) -> Path:
    executable = tmp_path / "python"
    executable.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n", encoding="utf-8")
    executable.chmod(0o755)
    return executable


@pytest.mark.parametrize("environment", ["libero", "vlabench"])
def test_installer_forwards_harness_build_inputs(tmp_path: Path, environment: str) -> None:
    bootstrap = _bootstrap(tmp_path)
    completed = _run(
        "robotics",
        "--python",
        str(bootstrap),
        "--env",
        environment,
        "--root",
        "/data/robotics",
        "--mirror",
        "/data/robotics/builds/mirrors",
        "--base-image",
        "explicit-base:tag",
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines() == [
        str(ROOT / "alphaapollo/common/execution/robotics/containers.py"),
        "build",
        "--env",
        environment,
        "--engine",
        "podman",
        "--root",
        "/data/robotics",
        "--mirror",
        "/data/robotics/builds/mirrors",
        "--base-image",
        "explicit-base:tag",
    ]


def test_liberopro_installer_forwards_verified_assets(tmp_path: Path) -> None:
    bootstrap = _bootstrap(tmp_path)
    completed = _run(
        "robotics",
        "--python",
        str(bootstrap),
        "--env",
        "liberopro",
        "--root",
        "/data/robotics",
        "--assets",
        "/data/liberopro-assets",
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines()[-4:] == [
        "--root",
        "/data/robotics",
        "--assets",
        "/data/liberopro-assets",
    ]
    assert "liberopro" in completed.stdout.splitlines()


def test_repository_has_no_top_level_libero_simulator_gitlinks() -> None:
    gitmodules = (ROOT / ".gitmodules").read_text(encoding="utf-8")
    assert 'submodule "third_party/libero"' not in gitmodules
    assert 'submodule "third_party/liberopro"' not in gitmodules
    assert not (ROOT / "requirements/robotics/pyproject.toml").exists()
    assert not (ROOT / "requirements/robotics/uv.lock").exists()
