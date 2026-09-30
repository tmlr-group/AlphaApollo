"""Contract tests for the repository and Robotics installation entry points."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DISPATCHER = REPOSITORY_ROOT / "requirements" / "install.sh"
ROBOTICS_INSTALLER = REPOSITORY_ROOT / "requirements" / "robotics" / "install.sh"


ROBOCASA_INSTALLER = REPOSITORY_ROOT / "requirements/robotics-robocasa/install.sh"


def test_environments_extra_declares_the_planner_image_decoder() -> None:
    """Raw Remote/custom backends must not rely on LIBERO's transitive Pillow."""

    tomllib = pytest.importorskip("tomllib")
    metadata = tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert "pillow>=10" in metadata["project"]["optional-dependencies"]["environments"]


def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ("bash", str(DISPATCHER), *arguments),
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
    )


def test_dispatcher_forwards_robotics_help() -> None:
    completed = _run("robotics", "--help")
    assert completed.returncode == 0
    assert "--env libero" in completed.stdout
    assert "OpenPI JAX/CUDA server" in completed.stdout


@pytest.mark.parametrize("source", ["libero", "openpi"])
def test_robotics_installer_reserves_pinned_source_paths_without_side_effects(
    source: str,
) -> None:
    environment = REPOSITORY_ROOT / "third_party" / source / ".alphaapollo-review-must-not-create"
    assert not environment.exists()

    completed = _run("robotics", "--env", "libero", "--venv", str(environment))

    assert completed.returncode == 2
    assert "inside a pinned Robotics source checkout" in completed.stderr
    assert "Initializing pinned Robotics sources" not in completed.stdout
    assert not environment.exists()


def test_robotics_installer_preserves_an_unowned_existing_directory(tmp_path: Path) -> None:
    environment = tmp_path / "existing environment"
    environment.mkdir()
    sentinel = environment / "keep.txt"
    sentinel.write_text("owned by the caller\n", encoding="utf-8")

    completed = _run("robotics", "--env", "libero", "--venv", str(environment))

    assert completed.returncode == 2
    assert "refusing to overwrite it" in completed.stderr
    assert sentinel.read_text(encoding="utf-8") == "owned by the caller\n"


def _write_executable(path: Path, contents: str) -> None:
    path.write_text(textwrap.dedent(contents).lstrip(), encoding="utf-8")
    path.chmod(0o755)


def _create_replacing_sync_fixture(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    repository = tmp_path / "repository"
    robotics = repository / "requirements" / "robotics"
    robotics.mkdir(parents=True)
    shutil.copy2(ROBOTICS_INSTALLER, robotics / "install.sh")
    (robotics / "pyproject.toml").write_text("[project]\nname = 'fixture'\n", encoding="utf-8")
    (robotics / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (robotics / "verify.py").write_text(
        textwrap.dedent(
            """
            import json
            import os
            import pathlib
            import sys

            venv = pathlib.Path(sys.prefix)
            marker = venv / ".alphaapollo-robotics-environment.json"
            config = venv / "libero" / "config.yaml"
            assert json.loads(marker.read_text(encoding="utf-8"))["environment"] == "libero"
            assert json.loads(config.read_text(encoding="utf-8"))["datasets"] == str(
                venv / "libero" / "datasets"
            )
            pathlib.Path(os.environ["FIXTURE_VERIFY_SENTINEL"]).write_text(
                "verified after sync\\n", encoding="utf-8"
            )
            """
        ).lstrip(),
        encoding="utf-8",
    )

    for source in ("libero", "liberopro"):
        checkout = repository / "third_party" / source
        for relative in (
            "setup.py",
            "libero/libero/__init__.py",
            "libero/libero/benchmark/__init__.py",
            "libero/libero/envs/__init__.py",
        ):
            path = checkout / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# fixture\n", encoding="utf-8")
    openpi = repository / "third_party" / "openpi"
    for relative in (
        "packages/openpi-client/pyproject.toml",
        "packages/openpi-client/src/openpi_client/__init__.py",
    ):
        path = openpi / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture\n", encoding="utf-8")

    commands = tmp_path / "commands"
    commands.mkdir()
    _write_executable(
        commands / "uname",
        """
        #!/usr/bin/env bash
        case "$1" in
          -s) echo Linux ;;
          -m) echo x86_64 ;;
          *) exit 1 ;;
        esac
        """,
    )
    _write_executable(
        commands / "git",
        """
        #!/usr/bin/env bash
        case " $* " in
          *" status "*) exit 0 ;;
          *" rev-parse "*) echo fixture-revision ;;
          *" submodule update "*) exit 0 ;;
          *) exit 0 ;;
        esac
        """,
    )
    _write_executable(
        commands / "python3.11",
        f"""
        #!/usr/bin/env bash
        if [[ "${{1:-}}" == "--version" ]]; then
          echo "Python 3.11.99"
          exit 0
        fi
        exec {shlex_quote(sys.executable)} "$@"
        """,
    )
    _write_executable(
        commands / "uv",
        f"""
        #!{sys.executable}
        import os
        import pathlib
        import shutil
        import sys
        import venv

        command = sys.argv[1]
        if command == "lock" or (command == "pip" and sys.argv[2] == "check"):
            raise SystemExit(0)
        if command == "venv":
            destination = pathlib.Path(sys.argv[-1])
        elif command == "sync":
            destination = pathlib.Path(os.environ["UV_PROJECT_ENVIRONMENT"])
            shutil.rmtree(destination)
        else:
            raise SystemExit(f"unexpected uv command: {{sys.argv}}")
        venv.EnvBuilder(with_pip=False, symlinks=True).create(destination)
        if command == "sync":
            site_packages = next(destination.glob("lib/python*/site-packages"))
            robosuite = site_packages / "robosuite"
            robosuite.mkdir(parents=True)
            (robosuite / "macros.py").write_text("FIXTURE = True\\n", encoding="utf-8")
        """,
    )
    environment = os.environ.copy()
    environment["PATH"] = f"{commands}{os.pathsep}{environment['PATH']}"
    return repository, robotics / "install.sh", environment


def shlex_quote(value: str) -> str:
    """Quote one generated shell argument without importing a fixture runtime."""

    return "'" + value.replace("'", "'\\''") + "'"


@pytest.mark.parametrize("skip_verify", [False, True])
def test_robotics_installer_restores_metadata_after_uv_replaces_the_venv(
    tmp_path: Path,
    skip_verify: bool,
) -> None:
    repository, installer, environment = _create_replacing_sync_fixture(tmp_path)
    venv_path = repository / "robotics-venv"
    verify_sentinel = tmp_path / "verify-ran.txt"
    environment["FIXTURE_VERIFY_SENTINEL"] = str(verify_sentinel)
    arguments = [
        "bash",
        str(installer),
        "--env",
        "libero",
        "--venv",
        str(venv_path),
    ]
    if skip_verify:
        arguments.append("--skip-verify")

    completed = subprocess.run(
        arguments,
        cwd=repository,
        env=environment,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Robotics environment is ready." in completed.stdout
    marker = json.loads(
        (venv_path / ".alphaapollo-robotics-environment.json").read_text(encoding="utf-8")
    )
    assert marker == {
        "schema_version": 1,
        "repository": str(repository.resolve()),
        "environment": "libero",
    }
    config = json.loads((venv_path / "libero" / "config.yaml").read_text(encoding="utf-8"))
    assert config["datasets"] == str(venv_path / "libero" / "datasets")
    assert verify_sentinel.exists() is (not skip_verify)


def test_robocasa_installer_help_needs_no_installed_runtime():
    result = subprocess.run(
        ["bash", str(ROBOCASA_INSTALLER), "--help"], text=True, capture_output=True
    )
    assert result.returncode == 0
    assert "RoboCasa365" in result.stdout
    assert "--assets" in result.stdout


def test_robocasa_installer_forwards_build_inputs_without_the_libero_installer(tmp_path):
    bootstrap = tmp_path / "python"
    bootstrap.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
    bootstrap.chmod(0o755)
    result = subprocess.run(
        [
            "bash",
            str(ROBOCASA_INSTALLER),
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
        str(REPOSITORY_ROOT / "alphaapollo/common/execution/robotics/containers.py"),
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
def test_robocasa_installer_rejects_invalid_inputs_before_build(arguments):
    result = subprocess.run(
        ["bash", str(ROBOCASA_INSTALLER), *arguments], text=True, capture_output=True
    )
    assert result.returncode == 2
    assert "RoboCasa installer:" in result.stderr
