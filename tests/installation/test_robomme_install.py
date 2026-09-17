"""Installation gates and verifier error handling; no simulated GPU claims."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
INSTALLER = ROOT / "requirements" / "robotics-robomme" / "install.sh"
DISPATCHER = ROOT / "requirements" / "robotics" / "install.sh"


@pytest.fixture
def interpreter(tmp_path):
    script = tmp_path / "python3.11"
    script.write_text(
        '#!/bin/bash\nif [[ "$1" == --version ]]; then echo "Python 3.11.0"; '
        f'else exec "{sys.executable}" "$@"; fi\n'
    )
    script.chmod(0o755)
    return script


@pytest.fixture
def verifier():
    spec = importlib.util.spec_from_file_location(
        "robomme_verifier", ROOT / "requirements" / "robotics-robomme" / "verify.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(*arguments):
    return subprocess.run(
        [
            "bash",
            str(DISPATCHER),
            "--env",
            "robomme",
            "--component",
            "policy",
            *map(str, arguments),
        ],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
    )


def test_installer_syntax_and_dedicated_help():
    result = subprocess.run(["bash", "-n", str(INSTALLER)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    result = subprocess.run(
        ["bash", str(INSTALLER), "--component", "policy", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "MME policy" in result.stdout
    assert "frozen uv.lock" in result.stdout
    assert "--source" in result.stdout


def test_unknown_option_and_missing_source_value_fail_before_installation():
    for arguments in [("--surprise",), ("--source", "--skip-verify")]:
        result = _run(*arguments)
        assert result.returncode == 2
        assert "installer" in result.stderr


def test_unowned_existing_environment_is_preserved(tmp_path, interpreter):
    environment = tmp_path / "existing"
    environment.mkdir()
    sentinel = environment / "keep.txt"
    sentinel.write_text("keep")
    result = _run("--python", interpreter, "--venv", environment)
    assert result.returncode == 2
    assert "refusing to overwrite" in result.stderr
    assert sentinel.read_text() == "keep"


def test_symlink_into_source_is_rejected(tmp_path, interpreter):
    source = tmp_path / "source"
    source.mkdir()
    link = tmp_path / "alias"
    link.symlink_to(source, target_is_directory=True)
    result = _run("--python", interpreter, "--source", source, "--venv", link / "env")
    assert result.returncode == 2
    assert "unsafe environment path" in result.stderr
    assert not (source / "env").exists()


def test_foreign_environment_marker_cannot_be_reused(tmp_path, interpreter):
    environment = tmp_path / "foreign"
    environment.mkdir()
    marker = environment / ".alphaapollo-robotics-environment.json"
    marker.write_text(json.dumps({"environment": "libero"}))
    before = marker.read_bytes()
    result = _run("--python", interpreter, "--venv", environment)
    assert result.returncode != 0
    assert "marker mismatch" in result.stderr
    assert marker.read_bytes() == before


def test_unpinned_checkout_is_rejected_without_creating_environment(tmp_path, interpreter):
    source = tmp_path / "source"
    source.mkdir()
    (source / "pyproject.toml").write_text("[project]")
    (source / "uv.lock").write_text("version = 1")
    # The fake uv is unreachable; fail before any dependency operation.
    executable = tmp_path / "uv"
    executable.write_text("#!/bin/bash\nexit 97\n")
    executable.chmod(0o755)
    result = subprocess.run(
        [
            "bash",
            str(INSTALLER),
            "--component",
            "policy",
            "--python",
            str(interpreter),
            "--source",
            str(source),
            "--venv",
            str(tmp_path / "new"),
        ],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert not (tmp_path / "new").exists()


def test_verifier_records_failure_and_does_not_claim_policy_evaluation(
    verifier, tmp_path, monkeypatch
):
    def fail(*_):
        raise RuntimeError("missing actual dependency")

    monkeypatch.setattr(verifier, "validate", fail)
    output = tmp_path / "failed.json"
    assert verifier.main(["--source", str(tmp_path), "--output", str(output)]) == 1
    report = json.loads(output.read_text())
    assert report["status"] == "failed"
    assert report["policy_evaluated"] is False
    assert report["formal_certification"] is False
    assert "missing actual dependency" in report["error"]
    assert "simulator" not in report


def test_verifier_preserves_existing_report(verifier, tmp_path):
    output = tmp_path / "existing.json"
    output.write_text("prior evidence")
    with pytest.raises(FileExistsError):
        verifier.main(["--source", str(tmp_path), "--output", str(output)])
    assert output.read_text() == "prior evidence"


def test_observation_validation_requires_aligned_history(verifier):
    np = pytest.importorskip("numpy")
    observation = {
        "front_rgb_list": np.arange(96, dtype=np.uint8).reshape(2, 4, 4, 3),
        "wrist_rgb_list": np.arange(96, dtype=np.uint8).reshape(2, 4, 4, 3),
        "joint_state_list": np.zeros((2, 7)),
        "gripper_state_list": np.zeros((1, 1)),
    }
    with pytest.raises(RuntimeError, match="unaligned"):
        verifier._observation(observation)
    observation["gripper_state_list"] = np.zeros((2, 1))
    assert verifier._observation(observation)["history_lengths"]["joint_state_list"] == 2


def test_component_choice_and_policy_mode_are_explicit():
    result = _run("--component", "unknown")
    assert result.returncode == 2
    assert "unsupported component" in result.stderr
    assert "policy" in _run("--help").stdout


def test_policy_verification_never_starts_simulator_or_model(verifier, tmp_path, monkeypatch):
    def dependencies(source, component):
        assert component == "policy"
        return {"fixture": "dependency verifier contract"}

    def forbidden(*args):
        raise AssertionError("policy dependency check must not start an environment")

    monkeypatch.setattr(verifier, "validate", dependencies)
    monkeypatch.setattr(verifier, "run", forbidden)
    output = tmp_path / "policy.json"
    assert (
        verifier.main(["--component", "policy", "--source", str(tmp_path), "--output", str(output)])
        == 0
    )
    report = json.loads(output.read_text())
    assert report["kind"] == "policy_dependencies"
    assert report["policy_evaluated"] is False
    assert "simulator" not in report


def test_verifier_rejects_unproven_maniskill_source(verifier, tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(verifier, "sys", SimpleNamespace(version_info=(3, 11)))
    monkeypatch.setattr(
        verifier, "_git", lambda source, *args: verifier.REVISION if args[0] == "rev-parse" else ""
    )
    monkeypatch.setattr(
        verifier.importlib.metadata, "version", lambda name: verifier.VERSIONS[name]
    )
    monkeypatch.setattr(
        verifier.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(tmp_path / "src" / "robomme" / "__init__.py")),
    )
    monkeypatch.setattr(
        verifier.importlib.metadata,
        "distribution",
        lambda name: SimpleNamespace(
            read_text=lambda _: json.dumps({"vcs_info": {"commit_id": "unverified-revision"}})
        ),
    )
    with pytest.raises(RuntimeError, match="official Git commit"):
        verifier.validate(tmp_path)


def test_uniform_renderer_output_is_not_ready(verifier):
    np = pytest.importorskip("numpy")
    observation = {
        "front_rgb_list": np.zeros((1, 4, 4, 3), dtype=np.uint8),
        "wrist_rgb_list": np.zeros((1, 4, 4, 3), dtype=np.uint8),
        "joint_state_list": np.zeros((1, 7)),
        "gripper_state_list": np.zeros((1, 1)),
    }
    with pytest.raises(RuntimeError, match="uniform RGB"):
        verifier._observation(observation)


def test_gpu_verification_requires_one_explicit_device(verifier, tmp_path, monkeypatch):
    monkeypatch.setenv("SAPIEN_RENDER_DEVICE", "cuda")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    output = tmp_path / "unrestricted.json"
    assert verifier.main(["--source", str(tmp_path), "--output", str(output)]) == 1
    report = json.loads(output.read_text())
    assert report["status"] == "failed"
    assert "one explicit CUDA_VISIBLE_DEVICES" in report["error"]
    assert "simulator" not in report


def test_policy_sync(tmp_path, interpreter):
    """The retained policy installer uses the official frozen lock with dev deps."""
    source = tmp_path / "policy source"
    source.mkdir()
    (source / "pyproject.toml").write_text("[project]")
    (source / "uv.lock").write_text("version = 1")
    capture = tmp_path / "uv.jsonl"
    uv = tmp_path / "uv"
    uv.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "with open(os.environ['UV_CAPTURE'], 'a') as log:\n"
        "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1] == 'venv':\n"
        "    target = pathlib.Path(sys.argv[-1]) / 'bin'\n"
        "    target.mkdir(parents=True)\n"
        "    (target / 'python').symlink_to(sys.executable)\n"
    )
    uv.chmod(0o755)
    git = tmp_path / "git"
    git.write_text(
        "#!/bin/bash\n"
        'if [[ "$3" == rev-parse ]]; then echo ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b; fi\n'
    )
    git.chmod(0o755)
    environment = tmp_path / "policy env"
    result = subprocess.run(
        [
            "bash",
            str(DISPATCHER),
            "--env",
            "robomme",
            "--component",
            "policy",
            "--source",
            str(source),
            "--venv",
            str(environment),
            "--python",
            str(interpreter),
            "--skip-verify",
        ],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "UV_CAPTURE": str(capture),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in capture.read_text().splitlines()]
    assert calls[1] == ["sync", "--project", str(source), "--python", str(interpreter), "--frozen"]
    assert calls[2] == ["pip", "check", "--python", str(environment / "bin/python")]
    marker = json.loads((environment / ".alphaapollo-robotics-environment.json").read_text())
    assert marker["environment"] == "mme"
    assert marker["source_revision"] == "ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b"
    assert (source / "uv.lock").read_text() == "version = 1"


@pytest.fixture
def maniskill(verifier, tmp_path, monkeypatch):
    from types import SimpleNamespace

    checkout = tmp_path / "ManiSkill"
    package = checkout / "mani_skill"
    package.mkdir(parents=True)
    origin = package / "__init__.py"
    origin.write_text("# real Git fixture\n")
    for arguments in (
        ("init", "-q"),
        ("add", "."),
        (
            "-c",
            "user.name=Tests",
            "-c",
            "user.email=tests@example.invalid",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "-qm",
            "fixture",
        ),
    ):
        subprocess.run(["git", "-C", str(checkout), *arguments], check=True)
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    monkeypatch.setattr(verifier, "MANISKILL", revision)
    monkeypatch.setattr(
        verifier.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(origin)),
    )
    return checkout, {"url": checkout.as_uri(), "dir_info": {"editable": True}}


def test_editable(verifier, maniskill):
    checkout, provenance = maniskill
    verifier.editable(provenance)


def test_dirty(verifier, maniskill):
    checkout, provenance = maniskill
    (checkout / "mani_skill/__init__.py").write_text("# changed source\n")
    with pytest.raises(RuntimeError, match="must be clean"):
        verifier.editable(provenance)


def test_revision(verifier, maniskill, monkeypatch):
    checkout, provenance = maniskill
    monkeypatch.setattr(verifier, "MANISKILL", "0" * 40)
    with pytest.raises(RuntimeError, match="official Git commit"):
        verifier.editable(provenance)


def test_shadowed(verifier, maniskill, tmp_path, monkeypatch):
    from types import SimpleNamespace

    checkout, provenance = maniskill
    monkeypatch.setattr(
        verifier.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(tmp_path / "foreign/__init__.py")),
    )
    with pytest.raises(RuntimeError, match="outside"):
        verifier.editable(provenance)


def test_unverified(verifier, maniskill):
    checkout, provenance = maniskill
    provenance["dir_info"] = {"editable": False}
    with pytest.raises(RuntimeError, match="official Git commit"):
        verifier.editable(provenance)
