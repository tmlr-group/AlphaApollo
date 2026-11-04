"""Offline deployment checks using constructed source and interpreter fixtures.

These exercise the installed launch boundary without the OpenPI submodule,
model dependencies, network, or GPU. They do not validate an upstream policy.
"""

from __future__ import annotations

import importlib.metadata
import os
import shutil
import subprocess
import venv
from dataclasses import dataclass
from pathlib import Path

import pytest

from alphaapollo.common.generation.vla.serving.openpi import SERVICE_ROOT
from alphaapollo.common.generation.vla.serving.openpi.openpi_policy_server import (
    OPENPI_SOURCE_REVISION,
)
from alphaapollo.workflows._robotics import deployment


def _executable(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


@dataclass(frozen=True)
class _OfflineService:
    source: Path
    resources: Path
    run_directory: Path
    recording: Path


@pytest.fixture
def offline_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _OfflineService:
    run_directory = tmp_path / "operator working directory"
    source = run_directory / "third_party" / "openpi"
    for name in (
        "pyproject.toml",
        "uv.lock",
        "src/openpi/__init__.py",
        "src/openpi/policies/policy_config.py",
        "src/openpi/serving/websocket_policy_server.py",
    ):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    resources = tmp_path / "installed site packages" / "openpi"
    shutil.copytree(SERVICE_ROOT, resources, ignore=shutil.ignore_patterns("__pycache__"))
    recording = tmp_path / "interpreter recording"
    recording.mkdir()
    bin_directory = tmp_path / "fake git bin"
    _executable(
        bin_directory / "git",
        """#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == '-C' && "$2" == "${FAKE_OPENPI_SOURCE:?}" ]] || exit 80
case "${3-} ${4-}" in
  'rev-parse HEAD') printf '%s\\n' "${FAKE_GIT_REVISION:?}" ;;
  'status --porcelain') printf '%s' "${FAKE_GIT_DIRTY-}" ;;
  *) exit 81 ;;
esac
""",
    )
    _executable(
        source / ".venv" / "bin" / "python",
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\\0' "$@" > "${FAKE_RECORDING:?}/arguments"
printf '%s' "$PWD" > "${FAKE_RECORDING:?}/cwd"
printf '%s' "${ALPHAAPOLLO_OPENPI_SOURCE:?}" > "${FAKE_RECORDING:?}/source"
exit 23
""",
    )
    for key in (
        "ALPHAAPOLLO_OPENPI_CHECKOUT_ROOT",
        "ALPHAAPOLLO_OPENPI_SOURCE",
        "ALPHAAPOLLO_OPENPI_VENV",
        "FAKE_GIT_DIRTY",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PATH", f"{bin_directory}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_OPENPI_SOURCE", str(source))
    monkeypatch.setenv("FAKE_GIT_REVISION", OPENPI_SOURCE_REVISION)
    monkeypatch.setenv("FAKE_RECORDING", str(recording))
    monkeypatch.chdir(run_directory)
    return _OfflineService(source, resources, run_directory, recording)


def _launch(service: _OfflineService) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "bash",
            str(service.resources / "serve_openpi_server.sh"),
            "--checkpoint",
            "gs://openpi-assets/checkpoints/pi05_libero",
            "--checkpoint-identity",
            "public-checkpoint",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )


@pytest.mark.parametrize("source_form", ["default", "relative", "absolute"])
def test_managed_service_uses_packaged_resources_outside_the_checkout(
    offline_service: _OfflineService,
    monkeypatch: pytest.MonkeyPatch,
    source_form: str,
) -> None:
    service = offline_service
    checkpoint = service.run_directory / "checkpoint with spaces"
    checkpoint.mkdir()
    options = {}
    if source_form != "default":
        options["source_checkout"] = (
            str(service.source)
            if source_form == "absolute"
            else os.path.relpath(service.source, service.run_directory)
        )
    spec = deployment._OpenPIDeploymentSpec(
        lifecycle="managed",
        host="127.0.0.1",
        port=8123,
        startup_timeout_s=5,
        infer_timeout_s=2,
        expected={"checkpoint_identity": "public-checkpoint"},
        checkpoint=str(checkpoint),
        shutdown_timeout_s=1,
        **options,
    )
    for attribute, filename in (
        ("_MANAGED_OPENPI_LAUNCHER", "serve_openpi_server.sh"),
        ("_MANAGED_OPENPI_RUNTIME", "_openpi_runtime.sh"),
        ("_MANAGED_OPENPI_SERVER", "openpi_policy_server.py"),
    ):
        monkeypatch.setattr(deployment, attribute, service.resources / filename)
    monkeypatch.setattr(deployment, "_require_port_available", lambda *_: None)
    # The resolved declaration must win over an unrelated inherited checkout.
    monkeypatch.setenv("ALPHAAPOLLO_OPENPI_SOURCE", "/unrelated/inherited/source")
    owned = deployment._start_managed_openpi(spec)
    assert owned is not None
    try:
        assert os.getsid(owned.process.pid) == owned.process.pid
        assert owned.process.wait(timeout=10) == 23
    finally:
        owned.close()

    assert service.recording.joinpath("arguments").read_bytes().split(b"\0") == [
        b"-I",
        str(service.resources / "openpi_policy_server.py").encode(),
        b"--host",
        b"127.0.0.1",
        b"--port",
        b"8123",
        b"--checkpoint",
        str(checkpoint).encode(),
        b"--checkpoint-identity",
        b"public-checkpoint",
        b"",
    ]
    assert service.recording.joinpath("cwd").read_text() == str(service.source)
    assert service.recording.joinpath("source").read_text() == str(service.source)
    assert len(owned.code_identity) == 3
    assert not (service.run_directory / "examples").exists()


def test_packaged_launcher_resolves_relative_source_and_interpreter_before_chdir(
    offline_service: _OfflineService, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = offline_service
    venv_root = service.run_directory / "separate runtime with spaces"
    shutil.copytree(service.source / ".venv", venv_root)
    monkeypatch.setenv("ALPHAAPOLLO_OPENPI_SOURCE", "third_party/openpi")
    monkeypatch.setenv("ALPHAAPOLLO_OPENPI_VENV", venv_root.name)

    result = _launch(service)

    assert result.returncode == 23, result.stderr
    assert service.recording.joinpath("cwd").read_text() == str(service.source)
    assert service.recording.joinpath("source").read_text() == str(service.source)


@pytest.mark.parametrize(
    ("invalid_source", "message"),
    [
        ("revision", "expected"),
        ("dirty", "local source changes"),
        ("missing", "missing src/openpi/policies/policy_config.py"),
    ],
)
def test_invalid_source_fails_before_starting_the_model_interpreter(
    offline_service: _OfflineService,
    monkeypatch: pytest.MonkeyPatch,
    invalid_source: str,
    message: str,
) -> None:
    service = offline_service
    if invalid_source == "revision":
        monkeypatch.setenv("FAKE_GIT_REVISION", "0" * 40)
    elif invalid_source == "dirty":
        monkeypatch.setenv("FAKE_GIT_DIRTY", " M src/openpi/__init__.py\n")
    else:
        (service.source / "src/openpi/policies/policy_config.py").unlink()

    result = _launch(service)

    assert result.returncode == 2
    assert message in result.stderr
    assert not service.recording.joinpath("arguments").exists()


@pytest.mark.parametrize("correct_import_origin", [True, False])
def test_isolated_interpreter_checks_import_origin_before_gpu_or_policy_loading(
    offline_service: _OfflineService,
    monkeypatch: pytest.MonkeyPatch,
    correct_import_origin: bool,
) -> None:
    service = offline_service
    runtime = service.run_directory / "isolated Python runtime"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(runtime)
    python = runtime / "bin" / "python"
    site_packages = Path(
        subprocess.run(
            [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    )
    # Install the actual independent parser into the isolated runtime. The copied
    # service folder intentionally has no Apollo bootstrap or source tree.
    distribution = importlib.metadata.distribution("alphacore-cli")
    for entry in distribution.files or ():
        if entry.parts[0] == "alphacore_cli" or entry.parts[0].startswith("alphacore_cli-"):
            destination = site_packages / entry
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(distribution.locate_file(entry), destination)
    if correct_import_origin:
        (site_packages / "pinned-openpi.pth").write_text(
            str(service.source / "src") + "\n", encoding="utf-8"
        )
    else:
        unrelated = site_packages / "openpi"
        unrelated.mkdir()
        (unrelated / "__init__.py").write_text(
            "raise RuntimeError('UNRELATED_OPENPI_WAS_EXECUTED')\n", encoding="utf-8"
        )
    (site_packages / "jax.py").write_text(
        "__version__ = 'offline-test'\n"
        "def default_backend(): return 'cpu'\n"
        "def devices(): return []\n",
        encoding="utf-8",
    )
    shadow = service.run_directory / "untrusted Python path"
    (shadow / "openpi").mkdir(parents=True)
    (shadow / "openpi/__init__.py").write_text(
        "raise RuntimeError('PYTHONPATH_SHADOW_WAS_EXECUTED')\n", encoding="utf-8"
    )
    monkeypatch.setenv("PYTHONPATH", str(shadow))
    monkeypatch.setenv("ALPHAAPOLLO_OPENPI_VENV", str(runtime))

    result = _launch(service)

    assert result.returncode != 0
    assert "PYTHONPATH_SHADOW_WAS_EXECUTED" not in result.stderr
    assert "UNRELATED_OPENPI_WAS_EXECUTED" not in result.stderr
    if correct_import_origin:
        assert "requires a JAX GPU backend" in result.stderr
    else:
        assert "outside the pinned source tree" in result.stderr
        assert "requires a JAX GPU backend" not in result.stderr
