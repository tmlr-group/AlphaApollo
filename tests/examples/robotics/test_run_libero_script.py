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
import shlex
import shutil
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
def test_run_composes_the_selected_deployment_and_cleans_up_generated_config(
    prepared_build: Path, tmp_path: Path, driver: str, agent: str, deployment: str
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
        "path = Path(sys.argv[sys.argv.index('--config') + 1])\n"
        "raw = compose_config_mapping(path)\n"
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
    else:
        assert options["lifecycle"] == "managed"
        assert options["checkpoint"] == env["ALPHAAPOLLO_OPENPI_CHECKPOINT"]
        assert Path(emitted["path"]).is_file()
    if driver == "agent" and agent in {"codex", "pi"}:
        runtime = emitted["config"]["runtimes"]["robot_agent"]["options"]
        assert runtime["agent"] == ("codex_app_server" if agent == "codex" else agent)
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
