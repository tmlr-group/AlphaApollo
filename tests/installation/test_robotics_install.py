"""Installer forwarding, compatibility and failure contracts; no image builds."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DISPATCHER = ROOT / "requirements/install.sh"
ROBOTICS = ROOT / "requirements/robotics/install.sh"
ROBOCASA = ROOT / "requirements/robotics-robocasa/install.sh"
ROBOMME = ROOT / "requirements/robotics-robomme/install.sh"


def run(*arguments, script=DISPATCHER, env=None):
    return subprocess.run(
        ["bash", str(script), *map(str, arguments)],
        capture_output=True,
        text=True,
        env=env,
    )


@pytest.fixture
def bootstrap(tmp_path):
    script = tmp_path / "bootstrap python"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "pathlib.Path(os.environ['CAPTURE']).write_text(json.dumps(sys.argv[1:]))\n"
        "raise SystemExit(int(os.environ.get('CAPTURE_EXIT', '0')))\n"
    )
    script.chmod(0o755)
    capture = tmp_path / "arguments.json"
    return script, capture, {**os.environ, "CAPTURE": str(capture)}


def test_decoder():
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert "pillow>=10" in metadata["project"]["optional-dependencies"]["environments"]


@pytest.mark.parametrize("script", [DISPATCHER, ROBOTICS, ROBOCASA, ROBOMME])
def test_syntax(script):
    result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((), "a domain is required"),
        (("math",), "unsupported domain"),
        (("robotics",), "--env is required"),
        (("robotics", "--env", "all"), "unsupported environment"),
        (("robotics", "--env", "libero"), "--root is required"),
        (("robotics", "--env", "libero", "--root"), "--root requires a value"),
        (("robotics", "--env", "libero", "--root", "--help"), "--root requires a value"),
        (("robotics", "--env", "libero", "--root", "root", "--engine", "uv"), "unsupported engine"),
        (("robotics", "--env", "libero", "--component", "policy"), "only for robomme"),
        (
            ("robotics", "--env", "robomme", "--component", "policy", "--root", "root"),
            "uses --venv",
        ),
        (
            ("robotics", "--env", "robomme", "--component", "policy", "--engine", "podman"),
            "uses --venv",
        ),
        (("robotics", "--env", "libero", "--venv", "old"), "venv options are retired"),
        (("robotics", "--env", "libero", "--source", "old"), "venv options are retired"),
        (("robotics", "--env", "libero", "--skip-verify"), "venv options are retired"),
    ],
)
def test_rejection(arguments, message):
    result = run(*arguments)
    assert result.returncode == 2
    assert message in result.stderr


@pytest.mark.parametrize(
    "environment", ["libero", "liberopro", "calvin", "robocasa", "robocasa365", "robomme"]
)
def test_forwarding(environment, bootstrap, tmp_path):
    python, capture, env = bootstrap
    storage = tmp_path / "container root"
    result = run("robotics", "--env", environment, "--root", storage, "--python", python, env=env)
    assert result.returncode == 0, result.stderr
    assert json.loads(capture.read_text()) == [
        str(ROOT / "alphaapollo/common/execution/robotics/containers.py"),
        "build",
        "--env",
        "robocasa" if environment == "robocasa365" else environment,
        "--engine",
        "podman",
        "--root",
        str(storage),
    ]
    assert not storage.exists()


@pytest.mark.parametrize(
    ("script", "environment"),
    [(ROBOCASA, "robocasa"), (ROBOMME, "robomme")],
)
def test_compatibility(script, environment, bootstrap, tmp_path):
    python, capture, env = bootstrap
    result = run("--root", tmp_path / "containers", "--python", python, script=script, env=env)
    assert result.returncode == 0, result.stderr
    assert json.loads(capture.read_text())[3] == environment


def test_failure(bootstrap, tmp_path):
    python, capture, env = bootstrap
    result = run(
        "robotics",
        "--env",
        "libero",
        "--root",
        tmp_path / "root",
        "--engine",
        "docker",
        "--python",
        python,
        env={**env, "CAPTURE_EXIT": "17"},
    )
    assert result.returncode == 17
    assert json.loads(capture.read_text())[5] == "docker"


def test_preservation(tmp_path):
    owned = tmp_path / "existing"
    owned.mkdir()
    sentinel = owned / "keep"
    sentinel.write_text("operator data")
    result = run("robotics", "--env", "robomme", "--venv", owned)
    assert result.returncode == 2
    assert sentinel.read_text() == "operator data"


def test_help():
    result = run("robotics", "--help")
    assert result.returncode == 0
    for value in ("libero", "liberopro", "calvin", "robocasa", "robomme", "--root", "policy"):
        assert value in result.stdout
