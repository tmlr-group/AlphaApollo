"""Offline contract tests for the vendored OpenPI server launchers.

Most tests replace ``uv`` and the OpenPI virtual-environment Python with tiny
recording executables. Import-provenance tests use stdlib-only temporary
environments and fake modules. Nothing installs JAX, downloads a checkpoint, or
starts a websocket server.
"""

from __future__ import annotations

import configparser
import os
import re
import stat
import subprocess
import venv
from pathlib import Path

import pytest
import yaml

from alphaapollo.common.generation.vla.serving.openpi_libero.openpi_policy_server import (
    OPENPI_SOURCE_REVISION,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SERVICES_ROOT = REPOSITORY_ROOT / "examples" / "robotics" / "services"
RUNTIME_HELPER = SERVICES_ROOT / "_openpi_runtime.sh"
SETUP_LAUNCHER = SERVICES_ROOT / "setup_openpi_server.sh"
SERVE_LAUNCHER = SERVICES_ROOT / "serve_openpi_server.sh"
SERVER_ENTRYPOINT = (
    REPOSITORY_ROOT
    / "alphaapollo/common/generation/vla/serving/openpi_libero/openpi_policy_server.py"
)
SMOKE_ENTRYPOINT = SERVICES_ROOT / "smoke_openpi_server.py"
OPENPI_ROOT = REPOSITORY_ROOT / "third_party" / "openpi"
OPENPI_UPSTREAM_SERVER = OPENPI_ROOT / "src" / "openpi" / "serving" / "websocket_policy_server.py"
OPENPI_REVISION = OPENPI_SOURCE_REVISION
OPENPI_URL = "https://github.com/Physical-Intelligence/openpi.git"


def _write_executable(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _launcher_environment(**overrides: str) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(overrides)
    return environment


def _run_serve(*arguments: str, environment: dict[str, str] | None = None):
    return subprocess.run(
        [str(SERVE_LAUNCHER), *arguments],
        cwd=REPOSITORY_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def _create_offline_venv(root: Path) -> Path:
    venv.EnvBuilder(with_pip=False).create(root)
    python = root / "bin" / "python"
    purelib = subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            "import sysconfig; print(sysconfig.get_path('purelib'))",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return Path(purelib)


def _require_openpi_source() -> None:
    if not OPENPI_UPSTREAM_SERVER.is_file():
        pytest.skip("the OpenPI submodule source is not initialized")
    status = subprocess.run(
        ["git", "submodule", "status", "--", "third_party/openpi"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if not status.startswith(f" {OPENPI_REVISION} "):
        pytest.skip("the OpenPI submodule is not at the reviewed revision")


@pytest.mark.parametrize("launcher", [RUNTIME_HELPER, SETUP_LAUNCHER, SERVE_LAUNCHER])
def test_launcher_has_valid_bash_syntax(launcher: Path) -> None:
    subprocess.run(["bash", "-n", str(launcher)], check=True)


@pytest.mark.parametrize("entrypoint", [SERVER_ENTRYPOINT, SMOKE_ENTRYPOINT])
def test_python_entrypoint_compiles(entrypoint: Path) -> None:
    compile(entrypoint.read_text(encoding="utf-8"), str(entrypoint), "exec")


def test_setup_initializes_only_the_top_level_openpi_submodule() -> None:
    setup = SETUP_LAUNCHER.read_text(encoding="utf-8")
    assert "submodule update --init --depth 1 -- third_party/openpi" in setup
    assert "--recursive" not in setup


def test_openpi_gitlink_is_the_reviewed_revision() -> None:
    staged_entry = subprocess.run(
        ["git", "ls-files", "--stage", "--", "third_party/openpi"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    metadata, path = staged_entry.split("\t", maxsplit=1)
    mode, revision, stage = metadata.split()
    assert path == "third_party/openpi"
    assert mode == "160000"
    assert stage == "0"
    assert revision == OPENPI_REVISION


def test_openpi_submodule_uses_the_official_repository() -> None:
    config = configparser.ConfigParser()
    config.read(REPOSITORY_ROOT / ".gitmodules", encoding="utf-8")
    section = config['submodule "third_party/openpi"']
    assert section["path"] == "third_party/openpi"
    assert section["url"] == OPENPI_URL


def test_openpi_pin_consumers_match_the_gitlink() -> None:
    """Keep independent identity checks synchronized with the authoritative pin."""

    entry = subprocess.run(
        ["git", "ls-files", "--stage", "--", "third_party/openpi"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    revision = entry.split()[1]
    consumers = (
        (
            "alphaapollo/common/generation/vla/serving/openpi_libero/_openpi_runtime.sh",
            "OPENPI_EXPECTED_SHA",
        ),
        (
            "alphaapollo/common/generation/vla/serving/openpi_libero/openpi_policy_server.py",
            "OPENPI_SOURCE_REVISION",
        ),
        ("alphaapollo/common/generation/vla/adapters/libero_openpi.py", "OPENPI_SOURCE_REVISION"),
        ("requirements/robotics/verify.py", "OPENPI_REVISION"),
        ("examples/robotics/services/smoke_openpi_server.py", "OPENPI_SOURCE_REVISION"),
    )
    for relative, variable in consumers:
        content = (REPOSITORY_ROOT / relative).read_text(encoding="utf-8")
        match = re.search(rf'^\s*(?:readonly )?{variable}\s*=\s*"([0-9a-f]+)"', content, re.M)
        assert match is not None, relative
        assert match.group(1) == revision, relative
    for name in ("local", "remote"):
        recipe = yaml.safe_load(
            (REPOSITORY_ROOT / f"alphaapollo/configs/deployment/openpi/{name}.yaml").read_text()
        )
        assert recipe["options"]["expected"]["openpi_source_revision"] == revision, name
    profile = yaml.safe_load(
        (
            REPOSITORY_ROOT
            / "alphaapollo/configs/evaluation_profile/robotics/libero/openpi_pi05_v1.yaml"
        ).read_text()
    )
    assert profile["authority_revision"] == revision


def test_setup_uses_one_frozen_uv_sync_in_the_isolated_environment(tmp_path: Path) -> None:
    _require_openpi_source()
    fake_bin = tmp_path / "bin"
    fake_venv = tmp_path / "openpi venv"
    calls_log = tmp_path / "uv-calls"
    arguments_log = tmp_path / "uv-arguments"
    cwd_log = tmp_path / "uv-cwd"
    project_environment_log = tmp_path / "uv-project-environment"
    lfs_environment_log = tmp_path / "uv-lfs-environment"
    fake_python_template = tmp_path / "fake-python"

    _write_executable(fake_python_template, "#!/usr/bin/env bash\nexit 0\n")
    _write_executable(
        fake_bin / "uv",
        """#!/usr/bin/env bash
set -euo pipefail
printf 'call\\0' >> "${FAKE_UV_CALLS_LOG:?}"
printf '%s\\0' "$@" > "${FAKE_UV_ARGUMENTS_LOG:?}"
printf '%s' "$PWD" > "${FAKE_UV_CWD_LOG:?}"
printf '%s' "${UV_PROJECT_ENVIRONMENT-}" > "${FAKE_UV_PROJECT_ENVIRONMENT_LOG:?}"
printf '%s' "${GIT_LFS_SKIP_SMUDGE-}" > "${FAKE_UV_LFS_ENVIRONMENT_LOG:?}"
mkdir -p "${UV_PROJECT_ENVIRONMENT:?}/bin"
cp "${FAKE_PYTHON_TEMPLATE:?}" "${UV_PROJECT_ENVIRONMENT}/bin/python"
chmod +x "${UV_PROJECT_ENVIRONMENT}/bin/python"
""",
    )
    environment = _launcher_environment(
        PATH=f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        ALPHAAPOLLO_OPENPI_VENV=str(fake_venv),
        FAKE_UV_CALLS_LOG=str(calls_log),
        FAKE_UV_ARGUMENTS_LOG=str(arguments_log),
        FAKE_UV_CWD_LOG=str(cwd_log),
        FAKE_UV_PROJECT_ENVIRONMENT_LOG=str(project_environment_log),
        FAKE_UV_LFS_ENVIRONMENT_LOG=str(lfs_environment_log),
        FAKE_PYTHON_TEMPLATE=str(fake_python_template),
    )

    result = subprocess.run(
        [str(SETUP_LAUNCHER)],
        cwd=REPOSITORY_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert calls_log.read_bytes().split(b"\0") == [b"call", b""]
    assert arguments_log.read_bytes().split(b"\0") == [
        b"sync",
        b"--frozen",
        b"--no-dev",
        b"",
    ]
    assert cwd_log.read_text(encoding="utf-8") == str(OPENPI_ROOT)
    assert project_environment_log.read_text(encoding="utf-8") == str(fake_venv)
    assert lfs_environment_log.read_text(encoding="utf-8") == "1"


@pytest.mark.parametrize(
    ("host_arguments", "expected_host"),
    [
        ([], "127.0.0.1"),
        (["--host", "0.0.0.0"], "0.0.0.0"),
    ],
)
def test_serve_execs_python_with_exact_arguments_and_never_runs_uv(
    tmp_path: Path, host_arguments: list[str], expected_host: str
) -> None:
    _require_openpi_source()
    fake_venv = tmp_path / "openpi venv"
    arguments_log = tmp_path / "python-arguments"
    cwd_log = tmp_path / "python-cwd"
    pid_log = tmp_path / "python-pid"
    uv_marker = tmp_path / "uv-was-run"
    injection_marker = tmp_path / "checkpoint-argument-was-evaluated"
    checkpoint = tmp_path / 'checkpoint with spaces; touch "$INJECTION_SENTINEL"'
    checkpoint.mkdir()
    checkpoint_identity = "sha256:0123456789abcdef"

    _write_executable(
        fake_venv / "bin" / "python",
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\\0' "$@" > "${FAKE_PYTHON_ARGUMENTS_LOG:?}"
printf '%s' "$PWD" > "${FAKE_PYTHON_CWD_LOG:?}"
printf '%s' "$$" > "${FAKE_PYTHON_PID_LOG:?}"
exit 23
""",
    )
    fake_bin = tmp_path / "bin"
    _write_executable(
        fake_bin / "uv",
        """#!/usr/bin/env bash
printf 'called' > "${FAKE_UV_MARKER:?}"
exit 91
""",
    )
    environment = _launcher_environment(
        PATH=f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        ALPHAAPOLLO_OPENPI_VENV=str(fake_venv),
        FAKE_PYTHON_ARGUMENTS_LOG=str(arguments_log),
        FAKE_PYTHON_CWD_LOG=str(cwd_log),
        FAKE_PYTHON_PID_LOG=str(pid_log),
        FAKE_UV_MARKER=str(uv_marker),
        INJECTION_SENTINEL=str(injection_marker),
    )

    process = subprocess.Popen(
        [
            str(SERVE_LAUNCHER),
            "--checkpoint",
            str(checkpoint),
            "--checkpoint-identity",
            checkpoint_identity,
            *host_arguments,
            "--port",
            "9123",
        ],
        cwd=REPOSITORY_ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stdout, stderr = process.communicate(timeout=10)

    assert process.returncode == 23, stderr
    assert int(pid_log.read_text(encoding="utf-8")) == process.pid
    assert cwd_log.read_text(encoding="utf-8") == str(OPENPI_ROOT)
    assert arguments_log.read_bytes().split(b"\0") == [
        b"-I",
        str(SERVER_ENTRYPOINT).encode(),
        b"--host",
        expected_host.encode(),
        b"--port",
        b"9123",
        b"--checkpoint",
        str(checkpoint).encode(),
        b"--checkpoint-identity",
        checkpoint_identity.encode(),
        b"",
    ]
    assert ("no authentication or TLS" in stdout) == (expected_host == "0.0.0.0")
    assert not uv_marker.exists(), "serving must not install or synchronize dependencies"
    assert not injection_marker.exists(), "the checkpoint argument was evaluated as shell code"


def test_serve_ignores_a_pythonpath_openpi_shadow(tmp_path: Path) -> None:
    _require_openpi_source()
    venv_root = tmp_path / "openpi venv"
    site_packages = _create_offline_venv(venv_root)
    (site_packages / "alphaapollo-openpi.pth").write_text(
        f"{OPENPI_ROOT / 'src'}\n", encoding="utf-8"
    )
    (site_packages / "jax.py").write_text(
        """__version__ = "test-cpu"

class Device:
    id = 0
    platform = "cpu"
    device_kind = "test CPU"

def default_backend():
    return "cpu"

def devices():
    return [Device()]
""",
        encoding="utf-8",
    )

    shadow_marker = "ambient shadow OpenPI was executed"
    shadow_init = tmp_path / "shadow" / "openpi" / "__init__.py"
    shadow_init.parent.mkdir(parents=True)
    shadow_init.write_text(f"raise RuntimeError({shadow_marker!r})\n", encoding="utf-8")

    result = _run_serve(
        "--checkpoint",
        "gs://openpi-assets/checkpoints/pi05_libero",
        "--checkpoint-identity",
        "openpi-assets/pi05_libero",
        environment=_launcher_environment(
            ALPHAAPOLLO_OPENPI_VENV=str(venv_root),
            PYTHONPATH=str(shadow_init.parents[1]),
        ),
    )

    assert result.returncode != 0
    assert "requires a JAX GPU" in result.stderr
    assert shadow_marker not in result.stderr


def test_serve_rejects_openpi_from_an_unrelated_virtualenv_before_jax(
    tmp_path: Path,
) -> None:
    _require_openpi_source()
    venv_root = tmp_path / "unrelated venv"
    site_packages = _create_offline_venv(venv_root)

    openpi_marker = "unrelated OpenPI package was executed"
    unrelated_init = site_packages / "openpi" / "__init__.py"
    unrelated_init.parent.mkdir()
    unrelated_init.write_text(f"raise RuntimeError({openpi_marker!r})\n", encoding="utf-8")
    jax_marker = "JAX was imported before OpenPI provenance validation"
    (site_packages / "jax.py").write_text(f"raise RuntimeError({jax_marker!r})\n", encoding="utf-8")

    result = _run_serve(
        "--checkpoint",
        "gs://openpi-assets/checkpoints/pi05_libero",
        "--checkpoint-identity",
        "openpi-assets/pi05_libero",
        environment=_launcher_environment(ALPHAAPOLLO_OPENPI_VENV=str(venv_root)),
    )

    assert result.returncode != 0
    assert "outside the pinned source tree" in result.stderr
    assert openpi_marker not in result.stderr
    assert jax_marker not in result.stderr


@pytest.mark.parametrize("port", ["0", "65536", "-1", "3.14", "not-a-port"])
def test_serve_rejects_invalid_ports_before_runtime_preflight(tmp_path: Path, port: str) -> None:
    result = _run_serve(
        "--checkpoint",
        "gs://openpi-assets/checkpoints/pi05_libero",
        "--port",
        port,
        environment=_launcher_environment(ALPHAAPOLLO_OPENPI_VENV=str(tmp_path / "missing-venv")),
    )

    assert result.returncode != 0
    assert "port" in result.stderr.lower()


@pytest.mark.parametrize("host", ["", "bad host"])
def test_serve_rejects_invalid_hosts_before_runtime_preflight(tmp_path: Path, host: str) -> None:
    result = _run_serve(
        "--checkpoint",
        "gs://openpi-assets/checkpoints/pi05_libero",
        "--checkpoint-identity",
        "openpi-assets/pi05_libero",
        "--host",
        host,
        environment=_launcher_environment(ALPHAAPOLLO_OPENPI_VENV=str(tmp_path / "missing-venv")),
    )

    assert result.returncode != 0
    assert "host" in result.stderr.lower()


def test_serve_requires_checkpoint_before_runtime_preflight(tmp_path: Path) -> None:
    result = _run_serve(
        environment=_launcher_environment(ALPHAAPOLLO_OPENPI_VENV=str(tmp_path / "missing-venv"))
    )

    assert result.returncode != 0
    assert "--checkpoint" in result.stderr


def test_serve_rejects_a_missing_local_checkpoint_before_runtime_preflight(
    tmp_path: Path,
) -> None:
    missing_checkpoint = tmp_path / "missing checkpoint"
    result = _run_serve(
        "--checkpoint",
        str(missing_checkpoint),
        environment=_launcher_environment(ALPHAAPOLLO_OPENPI_VENV=str(tmp_path / "missing-venv")),
    )

    assert result.returncode != 0
    assert "checkpoint" in result.stderr.lower()
    assert str(missing_checkpoint) not in result.stderr


def test_serve_requires_a_public_checkpoint_identity_before_runtime_preflight(
    tmp_path: Path,
) -> None:
    result = _run_serve(
        "--checkpoint",
        "gs://openpi-assets/checkpoints/pi05_libero",
        environment=_launcher_environment(ALPHAAPOLLO_OPENPI_VENV=str(tmp_path / "missing-venv")),
    )

    assert result.returncode != 0
    assert "--checkpoint-identity" in result.stderr


@pytest.mark.parametrize(
    "checkpoint",
    [
        "https://user:secret@example.com/checkpoint",
        "https://example.com/checkpoint?token=secret",
        "https://example.com/checkpoint#fragment",
    ],
)
def test_serve_rejects_credential_bearing_checkpoint_uris_before_runtime_preflight(
    tmp_path: Path, checkpoint: str
) -> None:
    result = _run_serve(
        "--checkpoint",
        checkpoint,
        "--checkpoint-identity",
        "safe-checkpoint-id",
        environment=_launcher_environment(ALPHAAPOLLO_OPENPI_VENV=str(tmp_path / "missing-venv")),
    )

    assert result.returncode != 0
    assert "ambient credentials" in result.stderr
    assert checkpoint not in result.stdout
    assert checkpoint not in result.stderr


def test_serve_reports_missing_virtual_environment(tmp_path: Path) -> None:
    missing_venv = tmp_path / "missing-venv"
    result = _run_serve(
        "--checkpoint",
        "gs://openpi-assets/checkpoints/pi05_libero",
        "--checkpoint-identity",
        "openpi-assets/pi05_libero",
        environment=_launcher_environment(ALPHAAPOLLO_OPENPI_VENV=str(missing_venv)),
    )

    assert result.returncode != 0
    combined_output = f"{result.stdout}\n{result.stderr}".lower()
    if OPENPI_UPSTREAM_SERVER.is_file():
        assert "venv" in combined_output or "setup_openpi_server.sh" in combined_output
    else:
        # A source-less checkout cannot reach the venv check, but it must still
        # fail locally and explain the absent pinned source without a download.
        assert "submodule" in combined_output or "openpi" in combined_output
