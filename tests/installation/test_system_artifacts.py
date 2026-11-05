"""Installer contracts using the real fetcher and a hash-bound offline validator."""

import base64
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[2]


@pytest.fixture
def artifact_project(tmp_path):
    configured = os.environ.get("ALPHA_ARTIFACT_TEST_BUNDLE")
    if not configured:
        pytest.skip("set ALPHA_ARTIFACT_TEST_BUNDLE to an approved fetch output or offline bundle")
    validator = Path(configured) / "package_combination.py"
    registry = json.loads((SOURCE / "artifacts/registry.json").read_text())
    assert hashlib.sha256(validator.read_bytes()).hexdigest() == registry["validator_sha256"]
    project = tmp_path / "project with spaces"
    (project / "scripts/setup").mkdir(parents=True)
    (project / "artifacts").mkdir()
    shutil.copy(SOURCE / "scripts/fetch_artifacts.py", project / "scripts")
    bundle = tmp_path / "bundle café"
    (bundle / "wheels").mkdir(parents=True)
    shutil.copy(validator, bundle)
    manifest = json.loads((SOURCE / "artifacts/combination.json").read_text())
    for name, item in manifest["packages"].items():
        stem = name.replace("-", "_")
        info = f"{stem}-0.1.0.dist-info"
        files = {
            f"{stem}/__init__.py": b"VALUE = 'approved'\n",
            f"{info}/METADATA": (
                f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1.0\nRequires-Python: >=3.10\n"
            ).encode(),
            f"{info}/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        }
        rows = [
            (
                path,
                "sha256="
                + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("="),
                str(len(data)),
            )
            for path, data in files.items()
        ]
        rows.append((f"{info}/RECORD", "", ""))
        record = io.StringIO()
        csv.writer(record, lineterminator="\n").writerows(rows)
        files[f"{info}/RECORD"] = record.getvalue().encode()
        filename = f"{stem}-0.1.0-py3-none-any.whl"
        target = bundle / "wheels" / filename
        with zipfile.ZipFile(target, "w") as archive:
            for path, data in files.items():
                archive.writestr(path, data)
        item.update(
            version="0.1.0",
            wheel_filename=filename,
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        )
    raw = json.dumps(manifest).encode()
    (project / "artifacts/combination.json").write_bytes(raw)
    (bundle / "manifest.json").write_bytes(raw)
    registry["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    (project / "artifacts/registry.json").write_text(json.dumps(registry))
    return project, bundle


def clean_environment():
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("ALPHADIANA_", "ALPHA_ARTIFACT_", "PIP_"))
    }


@pytest.fixture
def action(artifact_project, tmp_path):
    import yaml

    project, bundle = artifact_project
    action = yaml.safe_load((SOURCE / ".github/actions/setup-system/action.yml").read_text())
    script = tmp_path / "action.sh"
    script.write_text(action["runs"]["steps"][0]["run"])
    commands = tmp_path / "bin"
    commands.mkdir()
    python = commands / "python"
    python.write_text(
        '#!/bin/bash\nif [ "$1" = "-m" ]; then\n'
        '  printf "%s\\n" "$*" >> "$FIXTURE_PIP_LOG"\n  exit 0\nfi\n'
        'exec "$FIXTURE_PYTHON" "$@"\n'
    )
    docker = commands / "docker"
    docker.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$*" >> "$FIXTURE_DOCKER_LOG"\n'
        'if [ "$1" = "login" ]; then\n  cat > "$DOCKER_CONFIG/credential-fixture"\n'
        "  exit 0\nfi\nexit 73\n"
    )
    python.chmod(0o755)
    docker.chmod(0o755)
    env = clean_environment()
    env.update(
        PATH=f"{commands}:/usr/bin:/bin",
        RUNNER_TEMP=str(tmp_path),
        GITHUB_ENV=str(tmp_path / "github-env"),
        GITHUB_OUTPUT=str(tmp_path / "github-output"),
        ALPHA_ARTIFACT_BUNDLE=str(bundle),
        ALPHA_REGISTRY_TOKEN="fixture-secret",
        ALPHA_REGISTRY_USER="fixture-user",
        FIXTURE_PYTHON=sys.executable,
        FIXTURE_PIP_LOG=str(tmp_path / "pip.log"),
        FIXTURE_DOCKER_LOG=str(tmp_path / "docker.log"),
    )
    return project, bundle, script, env


def test_action_offline_validates_all_providers_and_persists_constraints(action, tmp_path):
    project, _, script, env = action
    result = subprocess.run(
        ["bash", str(script)], cwd=project, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "docker.log").exists()
    outputs = dict(
        line.split("=", 1) for line in (tmp_path / "github-output").read_text().splitlines()
    )
    target = Path(outputs["artifacts"])
    receipt = json.loads((target / "receipt.json").read_text())
    assert receipt["selected_packages"] == [
        "alphacore",
        "alphacore-cli",
        "alphacore-gui",
        "alphadiana",
        "alphahebe",
    ]
    assert receipt["candidate_override"] == "alphaapollo" and receipt["transport"] == "offline"
    constraints = Path(outputs["constraints"])
    assert len(constraints.read_text().splitlines()) == 5
    assert not any(
        line.startswith("alphaapollo @ ") for line in constraints.read_text().splitlines()
    )
    assert (
        tmp_path / "github-env"
    ).read_text() == f"PIP_CONSTRAINT={constraints}\nALPHA_ARTIFACT_TEST_BUNDLE={target}\n"
    assert "--constraint " + str(constraints) in (tmp_path / "pip.log").read_text()
    assert not list(tmp_path.glob("alpha-system.*/docker-config"))


def test_action_invalid_wheel_never_reaches_pip(action, tmp_path):
    project, bundle, script, env = action
    wheel = bundle / "wheels/alphahebe-0.1.0-py3-none-any.whl"
    wheel.write_bytes(wheel.read_bytes() + b"tampered")
    result = subprocess.run(
        ["bash", str(script)], cwd=project, env=env, capture_output=True, text=True
    )
    assert result.returncode != 0 and "wheel hash mismatch" in result.stderr
    assert not (tmp_path / "pip.log").exists()
    assert not (tmp_path / "github-env").exists()
    assert not list(tmp_path.glob("alpha-system.*/docker-config"))


@pytest.mark.parametrize("value", ["", "relative/path", "/nonexistent-approved-bundle"])
def test_missing_offline_bundle_never_fetches_or_installs(action, tmp_path, value):
    project, _, script, env = action
    env["ALPHA_ARTIFACT_BUNDLE"] = value
    result = subprocess.run(
        ["bash", str(script)], cwd=project, env=env, capture_output=True, text=True, timeout=10
    )
    assert result.returncode != 0
    assert "approved offline artifact bundle" in result.stdout + result.stderr
    assert not (tmp_path / "docker.log").exists()
    assert not (tmp_path / "pip.log").exists()
    assert not (tmp_path / "github-env").exists()
    assert not (tmp_path / "github-output").exists()
    assert not list(tmp_path.glob("alpha-system.*"))


def test_workflow_keeps_all_jobs_and_requires_explicit_offline_input():
    import yaml

    workflow = yaml.safe_load((SOURCE / ".github/workflows/ci.yml").read_text())
    assert workflow["permissions"] == {"contents": "read"}
    assert set(workflow["jobs"]) == {"test", "torch-contract", "robotics-boundary", "wheel"}
    events = workflow.get("on", workflow.get(True))
    assert events["workflow_dispatch"]["inputs"]["artifact_bundle"]["type"] == "string"
    assert events["workflow_dispatch"]["inputs"]["artifact_bundle"]["default"] == ""
    uses = [
        step
        for job in workflow["jobs"].values()
        for step in job["steps"]
        if step.get("uses") == "./.github/actions/setup-system"
    ]
    assert len(uses) == 4
    assert all(
        step["with"]
        == {"bundle": "${{ inputs.artifact_bundle || vars.ALPHAAPOLLO_ARTIFACT_BUNDLE }}"}
        for step in uses
    )
    assert all("if" not in step and "continue-on-error" not in step for step in uses)
    action = yaml.safe_load((SOURCE / ".github/actions/setup-system/action.yml").read_text())
    assert set(action["inputs"]) == {"bundle"}
    assert action["inputs"]["bundle"]["required"] is True
    command = action["runs"]["steps"][0]["run"]
    assert '--bundle "$ALPHA_ARTIFACT_BUNDLE"' in command
    assert "docker" not in command and "REGISTRY_TOKEN" not in command


def test_registry_side_effects_require_explicit_manual_selection():
    import yaml

    workflow = yaml.safe_load((SOURCE / ".github/workflows/publish-artifacts.yml").read_text())
    events = workflow.get("on", workflow.get(True))
    choice = events["workflow_dispatch"]["inputs"]["publish_registry"]
    assert choice["type"] == "boolean" and choice["default"] is False
    assert events["push"]["branches"] == ["main"]
    steps = workflow["jobs"]["publish"]["steps"]
    guarded = [
        step
        for step in steps
        if any(
            command in step.get("run", "")
            for command in ("docker build", "docker login", "docker push")
        )
    ]
    assert len(guarded) == 3
    assert all(
        step["if"] == "github.event_name == 'workflow_dispatch' && inputs.publish_registry"
        for step in guarded
    )
    verification = next(
        step for step in steps if "scripts/publish_artifacts.py" in step.get("run", "")
    )
    assert "if" not in verification
    evidence = next(
        step for step in steps if step.get("uses", "").startswith("actions/upload-artifact@")
    )
    assert evidence["if"] == "always()"
