# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""The command run_libero.sh emits must survive configuration parsing.

``--dry-run`` proves only that the script produced a string. These tests take
the argv it actually emits and push the overrides through the real override
parser against the real shipped leaf, which is where an override naming a key
the leaf does not define is rejected.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.workflows.config import ConfigError, compose_config_mapping
from alphaapollo.workflows.run import _apply_override

REPOSITORY_ROOT = Path(__file__).parents[3]
SCRIPT = REPOSITORY_ROOT / "examples/robotics/run_libero.sh"
RUNS_DIR = REPOSITORY_ROOT / "examples/robotics/configs/runs"


@pytest.fixture()
def prepared_build(tmp_path: Path) -> Path:
    build = tmp_path / "build"
    (build / "public").mkdir(parents=True)
    (build / "private").mkdir(parents=True)
    (build / "manifest.json").write_text("{}", encoding="utf-8")
    for half in ("public", "private"):
        (build / half / "test.parquet").write_text("", encoding="utf-8")
    return build


def _environment(prepared_build: Path, tmp_path: Path) -> dict[str, str]:
    return {
        "PATH": "/usr/bin:/bin",
        "ALPHAAPOLLO_LIBERO_DATASET": str(prepared_build),
        "ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT": str(tmp_path / "artifacts"),
        "ALPHAAPOLLO_ROBOTICS_RUN_DIR": str(tmp_path / "run"),
        "ALPHAAPOLLO_OPENPI_CHECKPOINT": "gs://openpi-assets/checkpoints/pi05_libero",
        "ALPHAAPOLLO_OPENPI_CHECKPOINT_IDENTITY": "openpi-assets/pi05_libero",
        "ALPHAAPOLLO_AGENT_BASE_URL": "http://127.0.0.1:8001/v1",
        "ALPHAAPOLLO_AGENT_MODEL": "served-model",
        "ALPHAAPOLLO_PI_PROVIDER": "openai-codex",
        "TMPDIR": str(tmp_path / "temporary"),
    }


def _run(
    prepared_build: Path,
    tmp_path: Path,
    *arguments: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *arguments],
        capture_output=True,
        text=True,
        env=_environment(prepared_build, tmp_path),
        check=False,
    )


@pytest.mark.parametrize(
    "arguments, message",
    [
        (("--agent-runtime", "unknown"), "--agent-runtime must be"),
        (("--codex-auth", "api_key"), "unknown option"),
        (("--codex-auth=subscription",), "unknown option"),
    ],
)
def test_removed_codex_options_fail_before_emitting_a_run(
    prepared_build: Path, tmp_path: Path, arguments: tuple[str, ...], message: str
) -> None:
    completed = _run(prepared_build, tmp_path, *arguments, "--dry-run")

    assert completed.returncode != 0
    assert message in completed.stderr
    assert completed.stdout == ""


def _emit(prepared_build: Path, tmp_path: Path, *arguments: str) -> list[str]:
    """Return the argv the script would run, without running it."""

    completed = _run(prepared_build, tmp_path, "--dry-run", *arguments)
    assert completed.returncode == 0, completed.stderr
    return shlex.split(completed.stdout)


def _overrides(argv: list[str]) -> list[str]:
    return [argv[index + 1] for index, item in enumerate(argv) if item == "--set"]


def _composed(
    argv: list[str],
    prepared_build: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Compose the leaf the way the runner does, before applying overrides.

    Composition resolves the leaf's ``oc.env`` interpolations, so the same
    operator values the script was given have to be visible here too.
    """

    for name, value in _environment(prepared_build, tmp_path).items():
        monkeypatch.setenv(name, value)
    config = Path(argv[argv.index("--config") + 1])
    assert config.parent == RUNS_DIR, config
    return compose_config_mapping(config)


@pytest.mark.parametrize("agent", ["codex", "pi"])
def test_external_dry_run_selects_the_shared_adapter_without_native_agent_endpoint(
    prepared_build: Path,
    tmp_path: Path,
    agent: str,
) -> None:
    env = _environment(prepared_build, tmp_path)
    env.pop("ALPHAAPOLLO_AGENT_BASE_URL")

    completed = subprocess.run(
        ["bash", str(SCRIPT), "--agent-runtime", agent, "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert f"libero_openpi_pi05_{agent}_agentic.yaml" in completed.stdout
    assert "ALPHAAPOLLO_AGENT_BASE_URL" not in completed.stderr
    assert "ALPHAAPOLLO_AGENT_MODEL" not in completed.stderr


@pytest.mark.parametrize(
    "driver,agent",
    [("agent", "alphaapollo"), ("direct", "alphaapollo"), ("agent", "pi"), ("agent", "codex")],
)
@pytest.mark.parametrize("deployment", ["local", "remote"])
@pytest.mark.parametrize("simulator", ["remote", "local"])
def test_run_composes_the_selected_deployment_and_cleans_up_generated_config(
    prepared_build: Path, tmp_path: Path, driver: str, agent: str, deployment: str, simulator: str
) -> None:
    # Execute the real shell path in a disposable checkout. The final Python
    # command composes its generated config, without starting any model or robot.
    checkout = tmp_path / "checkout"
    script = checkout / "examples/robotics/run_libero.sh"
    script.parent.mkdir(parents=True)
    shutil.copy2(SCRIPT, script)
    shutil.copytree(RUNS_DIR, script.parent / "configs/runs")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python"
    python_impl = bin_dir / "python_impl.py"
    python_impl.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "from alphaapollo.workflows.config import compose_config_mapping, parse_run_config\n"
        "from alphaapollo.workflows.run import _apply_override\n"
        "path = Path(sys.argv[sys.argv.index('--config') + 1])\n"
        "raw = compose_config_mapping(path)\n"
        "for i, item in enumerate(sys.argv):\n"
        "    if item == '--set': _apply_override(raw, sys.argv[i+1])\n"
        "parse_run_config(raw, base_dir=path.parent)\n"
        "print(json.dumps({'config': raw, 'path': str(path)}))\n"
    )
    python.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(python_impl))} "$@"\n'
    )
    python.chmod(0o755)
    for cli in ("pi", "codex"):
        executable = bin_dir / cli
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o755)
    env = _environment(prepared_build, tmp_path)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env["PYTHONPATH"] = str(REPOSITORY_ROOT)
    if deployment == "remote":
        env.pop("ALPHAAPOLLO_OPENPI_CHECKPOINT")

    completed = subprocess.run(
        [
            "bash",
            str(script),
            "--driver",
            driver,
            "--agent-runtime",
            agent,
            "--openpi",
            deployment,
            "--simulator",
            simulator,
            "--openpi-host",
            "robot.example.test",
            "--openpi-port",
            "8123",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    emitted = json.loads(completed.stdout.splitlines()[-1])
    options = emitted["config"]["deployment"]["options"]
    backend = emitted["config"]["environment"]["options"]["backend"]
    if simulator == "remote":
        assert backend == {
            "type": "remote",
            "options": {"endpoint": "http://127.0.0.1:8080", "version": 2, "adapter": "harness"},
        }
        assert emitted["config"]["evaluation_profile"]["profile_id"] == "harness_pi05_libero_v1"
        assert emitted["config"]["evaluation_profile"]["simulator_seed_scope"] == "episode"
    else:
        assert backend == {"type": "harness", "options": {}}
        assert emitted["config"]["evaluation_profile"]["profile_id"] == "harness_pi05_libero_v1"
        assert emitted["config"]["evaluation_profile"]["simulator_seed_scope"] == "episode"
    assert (
        options["expected"]["checkpoint_identity"] == env["ALPHAAPOLLO_OPENPI_CHECKPOINT_IDENTITY"]
    )
    if deployment == "remote":
        assert options["lifecycle"] == "external"
        assert options["host"] == "robot.example.test"
        assert options["port"] == 8123
        assert "checkpoint" not in options
        assert "shutdown_timeout_s" not in options
        assert not Path(emitted["path"]).exists()
        assert Path(emitted["path"]).parent == Path(env["TMPDIR"])
        assert not list((script.parent / "configs/runs").glob(".run_libero*"))
    else:
        assert options["lifecycle"] == "managed"
        assert options["checkpoint"] == env["ALPHAAPOLLO_OPENPI_CHECKPOINT"]
        assert Path(emitted["path"]).is_file()
    if driver == "agent" and agent in {"codex", "pi"}:
        runtime = emitted["config"]["runtimes"]["robot_agent"]["options"]
        assert runtime["agent"] == agent
        assert runtime["session"]["model"] == env["ALPHAAPOLLO_AGENT_MODEL"]
        if agent == "pi":
            assert runtime["session"]["provider"] == env["ALPHAAPOLLO_PI_PROVIDER"]


def test_pi_runtime_is_rejected_for_the_direct_driver(
    prepared_build: Path,
    tmp_path: Path,
) -> None:
    completed = _run(
        prepared_build,
        tmp_path,
        "--driver",
        "direct",
        "--agent-runtime",
        "pi",
        "--dry-run",
    )

    assert completed.returncode == 2
    assert "--agent-runtime is valid only with --driver agent" in completed.stderr


@pytest.mark.parametrize(
    "arguments",
    [
        ("--tools", "vla_act,finish"),
        ("--perception-endpoint", "http://127.0.0.1:8003/mcp"),
        ("--perception-provider", "sam3"),
        ("--perception-model", "facebook/sam3"),
    ],
)
def test_pi_runtime_rejects_tool_and_perception_overrides(
    prepared_build: Path,
    tmp_path: Path,
    arguments: tuple[str, ...],
) -> None:
    completed = _run(
        prepared_build,
        tmp_path,
        "--agent-runtime",
        "pi",
        "--dry-run",
        *arguments,
    )

    assert completed.returncode == 2
    assert (
        "--tools and --perception-* are fixed for external agent runtime recipes"
        in completed.stderr
    )


def test_the_perception_override_applies_to_the_shipped_leaf(
    prepared_build: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The composed config defines no `perception` key, and the parser creates
    no path.

    Three dotted overrides would each be rejected for crossing a key that does
    not exist, so the grant has to arrive as one whole mapping.
    """

    argv = _emit(
        prepared_build,
        tmp_path,
        "--tools",
        "segment,detect_objects",
        "--perception-endpoint",
        "http://127.0.0.1:8003/mcp",
        "--perception-model",
        "facebook/sam3",
    )
    raw = _composed(argv, prepared_build, tmp_path, monkeypatch)
    assert "perception" not in raw["driver"]["options"]

    for override in _overrides(argv):
        _apply_override(raw, override)

    assert raw["driver"]["options"]["perception"] == {
        "type": "mcp",
        "options": {
            "endpoint": "http://127.0.0.1:8003/mcp",
            "provider": "sam3",
            "model": "facebook/sam3",
        },
    }
    assert set(raw["runtimes"]["robot_agent"]["options"]["tools"]) == {
        "segment",
        "detect_objects",
        "vla_act",
        "finish",
    }


def test_every_emitted_override_applies_to_its_leaf(
    prepared_build: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No emitted override may name a path the composed config does not define."""

    argv = _emit(
        prepared_build,
        tmp_path,
        "--simulator",
        "local",
        "--task",
        "libero_object:0:pick_up_the_alphabet_soup_and_place_it_in_the_basket",
        "--record-dir",
        str(tmp_path / "record"),
        "--tools",
        "view_env_state,segment",
        "--perception-endpoint",
        "http://127.0.0.1:8003/mcp",
        "--perception-provider",
        "sam3-hf",
        "--perception-model",
        "facebook/sam3",
    )
    raw = _composed(argv, prepared_build, tmp_path, monkeypatch)
    for override in _overrides(argv):
        try:
            _apply_override(raw, override)
        except ConfigError as error:  # pragma: no cover - the failure is the point
            pytest.fail(f"emitted override {override!r} does not apply: {error}")

    assert raw["execution"]["coverage"]["suites"] == ["libero_object"]
    assert raw["driver"]["options"]["perception"]["options"]["provider"] == "sam3-hf"
    assert raw["driver"]["options"]["perception"]["options"]["model"] == "facebook/sam3"


@pytest.mark.parametrize(
    ("option", "value", "prefix"),
    (
        ("--perception-endpoint", 'http://x/mcp"evil', ()),
        (
            "--perception-provider",
            'sam3"evil',
            ("--perception-endpoint", "http://127.0.0.1:8003/mcp"),
        ),
        (
            "--perception-model",
            'facebook/sam3"evil',
            ("--perception-endpoint", "http://127.0.0.1:8003/mcp"),
        ),
    ),
)
def test_a_perception_value_that_would_break_the_json_is_refused(
    prepared_build: Path,
    tmp_path: Path,
    option: str,
    value: str,
    prefix: tuple[str, ...],
) -> None:
    """The override is JSON, so a quote would build a different mapping."""

    model = () if option == "--perception-model" else ("--perception-model", "facebook/sam3")
    completed = _run(
        prepared_build,
        tmp_path,
        "--dry-run",
        "--tools",
        "segment",
        *prefix,
        *model,
        option,
        value,
    )

    assert completed.returncode == 2
    assert "quotes or backslashes" in completed.stderr


_NEW_VALUE_OPTIONS = (
    "--tools",
    "--perception-endpoint",
    "--perception-provider",
    "--perception-model",
)


@pytest.mark.parametrize("driver", ["direct", "agent"])
def test_explicit_remote_simulator_endpoint_composes_independently_of_openpi(
    prepared_build, tmp_path, monkeypatch, driver
):
    argv = _emit(
        prepared_build,
        tmp_path,
        "--driver",
        driver,
        "--simulator-endpoint",
        "http://127.0.0.1:8765",
    )
    raw = _composed(argv, prepared_build, tmp_path, monkeypatch)
    for override in _overrides(argv):
        _apply_override(raw, override)
    from alphaapollo.workflows.config import parse_run_config
    from alphaapollo.workflows.resources import validate_composition_config

    config = parse_run_config(raw)
    validate_composition_config(config)
    assert config.environment.options["backend"]["type"] == "remote"
    assert config.environment.options["backend"]["options"]["endpoint"] == "http://127.0.0.1:8765"
    assert config.deployment.options["lifecycle"] == "managed"


@pytest.mark.parametrize(
    "arguments,message",
    [
        (("--record-dir", "/data/video"), "requires --simulator local"),
        (
            ("--simulator", "local", "--simulator-endpoint", "http://127.0.0.1:8080"),
            "requires --simulator remote",
        ),
        (("--simulator", "unknown"), "--simulator must be"),
        (("--simulator-endpoint", "ws://localhost:8080"), "HTTP(S) URL"),
        (("--simulator-endpoint", 'http://localhost:8080/"bad'), "quotes or backslashes"),
    ],
)
def test_simulator_options_fail_before_launch(prepared_build, tmp_path, arguments, message):
    completed = _run(prepared_build, tmp_path, *arguments, "--dry-run")
    assert completed.returncode == 2
    assert message in completed.stderr
    assert completed.stdout == ""


@pytest.mark.parametrize("option", _NEW_VALUE_OPTIONS)
@pytest.mark.parametrize(
    "form",
    (
        "missing",
        "empty",
        "empty-attached",
        "long-flag-value",
        "long-flag-value-attached",
        "short-flag-value",
        "short-flag-value-attached",
    ),
)
def test_every_new_value_option_rejects_a_missing_or_option_shaped_value(
    prepared_build: Path,
    tmp_path: Path,
    option: str,
    form: str,
) -> None:
    arguments = {
        "missing": (option,),
        "empty": (option, ""),
        "empty-attached": (f"{option}=",),
        "long-flag-value": (option, "--dry-run"),
        "long-flag-value-attached": (f"{option}=--dry-run",),
        "short-flag-value": (option, "-x"),
        "short-flag-value-attached": (f"{option}=-x",),
    }[form]

    completed = _run(prepared_build, tmp_path, *arguments)

    assert completed.returncode == 2
    assert f"{option} requires a value" in completed.stderr


@pytest.mark.parametrize(
    ("option", "value"),
    (
        ("--tools", "view_env_state"),
        ("--perception-endpoint", "http://127.0.0.1:8003/mcp"),
        ("--perception-provider", "sam3-hf"),
        ("--perception-model", "facebook/sam3"),
    ),
)
def test_every_new_value_option_is_rejected_for_the_direct_driver(
    prepared_build: Path,
    tmp_path: Path,
    option: str,
    value: str,
) -> None:
    completed = _run(
        prepared_build,
        tmp_path,
        "--dry-run",
        "--driver",
        "direct",
        option,
        value,
    )

    assert completed.returncode == 2
    assert "--tools and --perception-* apply only to --driver agent" in completed.stderr


@pytest.mark.parametrize(
    ("arguments", "message"),
    (
        (
            ("--perception-provider", "sam3-hf"),
            "--perception-provider requires --perception-endpoint",
        ),
        (
            ("--perception-provider=sam3-hf",),
            "--perception-provider requires --perception-endpoint",
        ),
        (
            ("--perception-model", "facebook/sam3"),
            "--perception-model requires --perception-endpoint",
        ),
        (
            ("--perception-model=facebook/sam3",),
            "--perception-model requires --perception-endpoint",
        ),
        (
            (
                "--tools",
                "segment",
                "--perception-endpoint",
                "http://127.0.0.1:8003/mcp",
            ),
            "--perception-endpoint requires --perception-model",
        ),
        (
            ("--tools", "segment"),
            "granting segment/detect_objects requires --perception-endpoint",
        ),
        (
            (
                "--perception-endpoint",
                "http://127.0.0.1:8003/mcp",
                "--perception-model",
                "facebook/sam3",
            ),
            "--perception-endpoint was given but no perception tool is granted",
        ),
    ),
)
def test_perception_options_are_never_silently_ignored(
    prepared_build: Path,
    tmp_path: Path,
    arguments: tuple[str, ...],
    message: str,
) -> None:
    completed = _run(prepared_build, tmp_path, "--dry-run", *arguments)

    assert completed.returncode == 2
    assert message in completed.stderr


def test_concurrent_external_launches_keep_unique_configs_and_clean_both(prepared_build, tmp_path):
    checkout = tmp_path / "checkout"
    script = checkout / "examples/robotics/run_libero.sh"
    script.parent.mkdir(parents=True)
    shutil.copy2(SCRIPT, script)
    shutil.copytree(RUNS_DIR, script.parent / "configs/runs")
    binaries = tmp_path / "bin"
    binaries.mkdir()
    implementation = binaries / "capture.py"
    implementation.write_text(
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "from alphaapollo.workflows.config import compose_config_mapping\n"
        "path = Path(sys.argv[sys.argv.index('--config') + 1])\n"
        "root = Path(os.environ['CAPTURE_ROOT'])\n"
        "(root / (os.environ['CAPTURE_ID'] + '.ready')).touch()\n"
        "deadline = time.monotonic() + 10\n"
        "while len(list(root.glob('*.ready'))) != 2:\n"
        "    assert time.monotonic() < deadline, 'second launcher did not arrive'\n"
        "    time.sleep(0.01)\n"
        "raw = compose_config_mapping(path)\n"
        "print(json.dumps({'path': str(path), 'host': raw['deployment']['options']['host']}))\n"
    )
    python = binaries / "python"
    python.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(implementation))} "$@"\n'
    )
    python.chmod(0o755)
    captures = tmp_path / "captures"
    captures.mkdir()
    children = []
    try:
        for index in range(2):
            env = _environment(prepared_build, tmp_path)
            env.update(
                PATH=f"{binaries}:{env['PATH']}",
                PYTHONPATH=str(REPOSITORY_ROOT),
                CAPTURE_ROOT=str(captures),
                CAPTURE_ID=str(index),
                ALPHAAPOLLO_ROBOTICS_RUN_DIR=str(tmp_path / f"run-{index}"),
            )
            env.pop("ALPHAAPOLLO_OPENPI_CHECKPOINT")
            children.append(
                subprocess.Popen(
                    [
                        "bash",
                        str(script),
                        "--driver",
                        "direct",
                        "--openpi",
                        "remote",
                        "--openpi-host",
                        f"policy-{index}.example.test",
                    ],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
            )
        receipts = []
        for child in children:
            output, error = child.communicate(timeout=20)
            assert child.returncode == 0, error
            receipts.append(json.loads(output.splitlines()[-1]))
        assert receipts[0]["path"] != receipts[1]["path"]
        assert [item["host"] for item in receipts] == [
            "policy-0.example.test",
            "policy-1.example.test",
        ]
        assert all(not Path(item["path"]).exists() for item in receipts)
        assert not list((script.parent / "configs/runs").glob(".run_libero*"))
    finally:
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)


@pytest.mark.parametrize("driver", ["direct", "agent"])
@pytest.mark.parametrize("adapter", ["harness"])
def test_remote_adapter_binds_matching_profile(
    prepared_build, tmp_path, monkeypatch, driver, adapter
):
    argv = _emit(prepared_build, tmp_path, "--driver", driver, "--adapter", adapter)
    raw = _composed(argv, prepared_build, tmp_path, monkeypatch)
    for override in _overrides(argv):
        _apply_override(raw, override)
    from alphaapollo.workflows.config import parse_run_config
    from alphaapollo.workflows.resources import validate_composition_config

    config = parse_run_config(raw)
    validate_composition_config(config)
    assert config.environment.options["backend"]["options"]["adapter"] == adapter
    assert config.evaluation_profile.simulator_seed_scope == (
        "episode" if adapter == "harness" else "task_environment"
    )
    assert (config.evaluation_profile.profile_id == "harness_pi05_libero_v1") is (
        adapter == "harness"
    )


@pytest.mark.parametrize(
    "arguments,message",
    [
        (("--adapter", "unknown"), "--adapter must be"),
        (("--adapter",), "requires a value"),
        (("--adapter=",), "requires a value"),
        (("--adapter", "native"), "native was removed"),
    ],
)
def test_unsupported_adapter_rejected_before_run(prepared_build, tmp_path, arguments, message):
    result = _run(prepared_build, tmp_path, *arguments)
    assert result.returncode == 2
    assert message in result.stderr


@pytest.mark.parametrize("tool", ["segment", "detect_objects"])
def test_local_perception_enables_depth_and_passes_resource_validation(
    prepared_build, tmp_path, monkeypatch, tool
):
    from alphaapollo.workflows.config import parse_run_config
    from alphaapollo.workflows.resources import validate_composition_config

    argv = _emit(
        prepared_build,
        tmp_path,
        "--simulator",
        "local",
        "--tools",
        tool,
        "--perception-endpoint",
        "http://127.0.0.1:8003/mcp",
        "--perception-model",
        "facebook/sam3",
    )
    raw = _composed(argv, prepared_build, tmp_path, monkeypatch)
    for override in _overrides(argv):
        _apply_override(raw, override)
    assert raw["environment"]["options"]["backend"] == {
        "type": "harness",
        "options": {"enable_depth": True},
    }
    validate_composition_config(parse_run_config(raw))
