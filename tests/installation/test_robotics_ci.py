"""Check the actual CI shell commands against the supported container CLI."""

from __future__ import annotations

import configparser
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from alphaapollo.common.execution.robotics import containers as container

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
STEPS = WORKFLOW["jobs"]["robotics-container"]["steps"]
COMMANDS = [
    step["run"]
    for step in STEPS
    if "run" in step
    and ("bash requirements/install.sh " in step["run"] or "containers.py exec" in step["run"])
]


def test_matrix():
    steps = WORKFLOW["jobs"]["test"]["steps"]
    initialization = next(
        index
        for index, step in enumerate(steps)
        if "git submodule update --init --depth 1 third_party/vla-evaluation-harness"
        in step.get("run", "")
    )
    suite = next(
        index for index, step in enumerate(steps) if step.get("run") == "python -m pytest -q"
    )
    assert initialization < suite
    assert "if" not in steps[initialization]
    assert container.REVISION in steps[initialization]["run"]


def test_matrix_installs_and_executes_the_harness_before_the_common_suite():
    steps = WORKFLOW["jobs"]["test"]["steps"]
    installation = next(
        index
        for index, step in enumerate(steps)
        if step.get("run")
        == 'python -m pip install -e ".[dev]" -e third_party/vla-evaluation-harness'
    )
    gate = next(
        index
        for index, step in enumerate(steps)
        if "resolve('vla_eval.benchmarks.libero.benchmark', 'LIBEROBenchmark')"
        in step.get("run", "")
    )
    suite = next(
        index for index, step in enumerate(steps) if step.get("run") == "python -m pytest -q"
    )
    assert installation < gate < suite
    assert "if" not in steps[installation]
    assert "if" not in steps[gate]
    assert (
        "tests/common/execution/robotics/test_libero_backend.py::"
        "test_libero_backend_uses_simulator_success_signal_and_publishes_artifacts"
    ) in steps[gate]["run"]


def test_submodules():
    modules = configparser.ConfigParser()
    modules.read(ROOT / ".gitmodules")
    paths = {modules[section]["path"] for section in modules.sections()}
    for job in WORKFLOW["jobs"].values():
        for step in job["steps"]:
            for line in step.get("run", "").splitlines():
                if not line.strip().startswith("git submodule update "):
                    continue
                tokens = shlex.split(line)
                if tokens[:3] == ["git", "submodule", "update"]:
                    requested = [token for token in tokens if token.startswith("third_party/")]
                    assert requested
                    assert set(requested) <= paths


@pytest.mark.parametrize(
    "script",
    [step["run"] for job in WORKFLOW["jobs"].values() for step in job["steps"] if "run" in step],
)
def test_syntax(script):
    result = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("script", COMMANDS)
def test_commands(script, tmp_path, monkeypatch):
    """Run CI shell expansion, then parse captured arguments with the real CLI."""
    binary = tmp_path / "bin"
    binary.mkdir()
    python = binary / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "pathlib.Path(os.environ['CAPTURE']).write_text(json.dumps(sys.argv[1:]))\n"
        "raise SystemExit(int(os.environ.get('CAPTURE_EXIT', '0')))\n"
    )
    python.chmod(0o755)
    storage = tmp_path / "container root"
    (storage / "verify").mkdir(parents=True)
    capture = tmp_path / "arguments.json"
    environment = {
        **os.environ,
        "PATH": f"{binary}{os.pathsep}{os.environ['PATH']}",
        "PYTHON": str(python),
        "ROBOTICS_ROOT": str(storage),
        "CAPTURE": str(capture),
    }
    # Execute the actual first command, including redirects. Subsequent checks
    # require real simulator output and remain the hosted Docker job's work.
    command = script.replace("\\\n", "").splitlines()[0]
    result = subprocess.run(
        ["bash", "-e", "-c", command], cwd=ROOT, env=environment, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    arguments = json.loads(capture.read_text())
    assert (
        Path(arguments[0]).resolve() == ROOT / "alphaapollo/common/execution/robotics/containers.py"
    )
    parsed = []

    def record(args):
        parsed.append(args)
        return 0

    monkeypatch.setattr(container, "build", record)
    monkeypatch.setattr(container, "run", record)
    assert container.main(arguments[1:]) == 0
    args = parsed.pop()
    assert args.engine == "docker"
    assert args.env == "libero"
    assert args.root == str(storage)
    assert args.gpu is None
    if args.command == "exec":
        assert args.remainder[:5] == [
            "env",
            "MUJOCO_GL=osmesa",
            "PYOPENGL_PLATFORM=osmesa",
            "MPLBACKEND=Agg",
            "python",
        ]
        program = args.remainder[5:]
        if program[0] == "-m":
            from alphaapollo.data_preprocess.robotics.prepare_libero import _parser

            assert program[1] == "alphaapollo.data_preprocess.robotics.prepare_libero"
            prepared = _parser().parse_args(program[2:])
            assert prepared.output_root == storage / "data"
            assert prepared.suite == "libero_spatial"
            assert prepared.format == "parquet"
        else:
            assert program == ["/opt/alphaapollo/requirements/robotics/verify.py"]
    result = subprocess.run(
        ["bash", "-e", "-c", command],
        cwd=ROOT,
        env={**environment, "CAPTURE_EXIT": "17"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 17
