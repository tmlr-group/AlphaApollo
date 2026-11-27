"""Failure and isolation contracts for the lightweight development commands."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts import check_dev, check_package, doctor

ROOT = Path(__file__).resolve().parents[3]


def test_optional_executable_absence_is_reported(monkeypatch):
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    assert doctor.command(["ollama", "--version"]) == {
        "status": "unavailable",
        "executable": None,
        "value": None,
    }


def test_unavailable_probe_is_not_zero():
    result = doctor.command([sys.executable, "-c", "raise SystemExit(3)"])
    assert result["status"] == "unavailable"
    assert result["value"] is None


def test_version_probe_accepts_successful_stderr_output():
    result = doctor.command(
        [
            sys.executable,
            "-c",
            "import sys; print('backend version 1', file=sys.stderr)",
        ]
    )
    assert result["status"] == "ok"
    assert result["value"] == "backend version 1"


def test_import_diagnostic_detects_wrong_checkout(tmp_path):
    result = doctor.module_record("alphaapollo", {"alphaapollo": ["alphaapollo"]}, tmp_path)
    assert "unexpected origin: outside expected checkout" in result["issues"]


def test_import_diagnostic_reports_competing_owners(monkeypatch):
    monkeypatch.setattr(doctor, "distribution_record", lambda name: {"name": name})
    result = doctor.module_record("alphacore", {"alphacore": ["alphaapollo", "alphacore"]})
    assert "ambiguous distribution ownership: 2 owners" in result["issues"]


def test_import_diagnostic_detects_shadowing_without_expected_checkout(monkeypatch, tmp_path):
    monkeypatch.setattr(
        doctor,
        "distribution_record",
        lambda name: {
            "name": name,
            "source_path": str(tmp_path),
            "editable": True,
        },
    )
    result = doctor.module_record("alphaapollo", {"alphaapollo": ["alphaapollo"]})
    assert "unexpected origin: outside owning distribution source/location" in result["issues"]


def test_direct_url_does_not_expose_remote_credentials(monkeypatch):
    class Distribution:
        version = "1"

        def locate_file(self, path):
            return "/installed"

        def read_text(self, name):
            return json.dumps({"url": "https://user:secret@example.org/private?token=secret"})

    monkeypatch.setattr(doctor.metadata, "distribution", lambda name: Distribution())
    record = doctor.distribution_record("example")
    assert record["source_host"] == "example.org"
    assert "secret" not in json.dumps(record)
    assert "private" not in json.dumps(record)


def test_fast_check_propagates_failure_and_stops(tmp_path):
    marker = tmp_path / "should-not-exist"
    status = check_dev.run_checks(
        [
            [sys.executable, "-c", "raise SystemExit(7)"],
            [sys.executable, "-c", f"open({str(marker)!r}, 'w').close()"],
        ],
        root=tmp_path,
    )
    assert status == 7
    assert not marker.exists()


def test_installer_preserves_existing_non_environment(tmp_path):
    target = tmp_path / "my files"
    target.mkdir()
    sentinel = target / "keep.txt"
    sentinel.write_text("keep")
    result = subprocess.run(
        [
            "bash",
            str(ROOT / "install/setup.sh"),
            "--python",
            sys.executable,
            "--venv",
            str(target),
            "--extras",
            "dev-light",
            "--skip-verify",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "choose a fresh --venv path" in result.stderr
    assert sentinel.read_text() == "keep"


def test_installer_rejects_conflicting_verification_before_install(tmp_path):
    target = tmp_path / "not-created"
    result = subprocess.run(
        [
            "bash",
            str(ROOT / "install/setup.sh"),
            "--venv",
            str(target),
            "--skip-verify",
            "--verify-fast",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "not both" in result.stderr
    assert not target.exists()


def test_wheel_origin_check_refuses_source_access():
    import pytest

    # pytest's cwd may expose the source egg-info before editable dist-info.
    # Either metadata or the resolved source path must prevent a wheel claim.
    with pytest.raises(RuntimeError, match="editable distribution|unexpected import origin"):
        check_package.check_origins(None)


def test_source_check_accepts_repeated_metadata_for_the_same_owner():
    result = check_package.check_origins(ROOT)
    assert Path(result["origins"]["alphaapollo"]).is_relative_to(ROOT)


def test_source_check_rejects_a_second_distribution_owner(monkeypatch):
    import pytest

    original = check_package.metadata.packages_distributions()
    monkeypatch.setattr(
        check_package.metadata,
        "packages_distributions",
        lambda: {**original, "alphacore": ["alphacore", "alphaapollo"]},
    )
    with pytest.raises(RuntimeError, match="ambiguous distribution ownership"):
        check_package.check_origins(ROOT)


def test_local_recipe_is_small_and_uses_production_adapter():
    from alphaapollo.workflows import load_run_config

    config = load_run_config(ROOT / "examples/basic/local_inference/workflow.yaml")
    assert len(config.workflow.roles) == len(config.workflow.steps) == 1
    assert not config.verifiers
    options = config.runtimes["solver"].options
    assert options["backend"]["type"] == "openai_compatible"
    assert options["backend"]["options"]["base_url"] == "http://127.0.0.1:8080/v1"
    assert options["backend"]["options"]["max_retries"] == 0
    assert options["sampling"]["max_tokens"] == 128
    assert options["max_turns"] == config.execution.concurrency == 1


def test_batch_fixture_has_twenty_unique_public_inputs():
    rows = [
        json.loads(line)
        for line in (ROOT / "examples/basic/local_inference/batch.jsonl").read_text().splitlines()
    ]
    assert len(rows) == len({row["id"] for row in rows}) == 20
    assert all(row["question"] and row["expected"] for row in rows)


def test_inspector_refuses_an_empty_run(tmp_path):
    from examples.basic.local_inference.inspect_results import inspect

    for name in ("inputs.jsonl", "workflow_results.jsonl", "trajectories.jsonl"):
        (tmp_path / name).write_text("")
    assert inspect(tmp_path, tmp_path / "inputs.jsonl")["execution_issues"]


def test_inspector_preserves_missing_usage_and_detects_duplicate_trajectories(tmp_path):
    from examples.basic.local_inference.inspect_results import inspect

    (tmp_path / "inputs.jsonl").write_text(json.dumps({"id": "one", "expected": "5"}) + "\n")
    result = {
        "input_id": "one",
        "status": "completed",
        "output": {
            "final_text": "5",
            "trajectory_ref": "t",
        },
    }
    trajectory = {
        "task_id": "t",
        "turns": [
            {
                "generation_response": {
                    "content": "5",
                    "usage": {},
                }
            }
        ],
    }
    (tmp_path / "workflow_results.jsonl").write_text(json.dumps(result) + "\n")
    (tmp_path / "trajectories.jsonl").write_text((json.dumps(trajectory) + "\n") * 2)
    report = inspect(tmp_path, tmp_path / "inputs.jsonl")
    assert "duplicate trajectory identities" in report["execution_issues"]
    assert report["rows"][0]["responses"][0]["usage"] is None


def _run_install_verification(tmp_path, *, skip="0", fast="0", fail=False):
    import os

    interpreter = tmp_path / "python"
    calls = tmp_path / "calls.jsonl"
    interpreter.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['VERIFY_CALLS'], 'a') as stream:\n"
        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "raise SystemExit(7 if os.environ.get('VERIFY_FAIL') == '1' else 0)\n"
    )
    interpreter.chmod(0o755)
    source = (ROOT / "install/setup.sh").read_text()
    start = source.index('if [ "$SKIP_VERIFY" -eq 1 ]; then')
    end = source.index(
        "\n# --------------------------------------------------------------------------", start
    )
    shell = (
        'set -euo pipefail\nlog() { printf "%s\\n" "$*"; }\n'
        'PIP=("$VPY" -m pip)\n' + source[start:end]
    )
    result = subprocess.run(
        ["bash", "-c", shell],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "VPY": str(interpreter),
            "VENV_DIR": str(tmp_path),
            "SKIP_VERIFY": skip,
            "VERIFY_FAST": fast,
            "VERIFY_CALLS": str(calls),
            "VERIFY_FAIL": "1" if fail else "0",
        },
    )
    commands = (
        [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []
    )
    return result, commands


def test_default_install_verification_checks_dependencies_and_base_api(tmp_path):
    result, commands = _run_install_verification(tmp_path)
    assert result.returncode == 0, result.stderr
    assert commands[0] == ["-m", "pip", "check"]
    assert len(commands) == 2 and commands[1][0] == "-c"
    assert "from alphaapollo.execution import execute_problem" in commands[1][1]
    assert "qualification are separate" in result.stdout


def test_install_verification_stops_on_dependency_failure(tmp_path):
    result, commands = _run_install_verification(tmp_path, fail=True)
    assert result.returncode == 7
    assert commands == [["-m", "pip", "check"]]
    assert "installation checks passed" not in result.stdout


def test_fast_install_verification_runs_the_existing_development_checks(tmp_path):
    result, commands = _run_install_verification(tmp_path, fast="1")
    assert result.returncode == 0, result.stderr
    assert commands[-1] == ["scripts/check_dev.py"]


def test_skipped_install_verification_runs_no_checks(tmp_path):
    result, commands = _run_install_verification(tmp_path, skip="1")
    assert result.returncode == 0, result.stderr
    assert commands == []
