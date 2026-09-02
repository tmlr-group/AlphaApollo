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

import shlex
import subprocess
from pathlib import Path
from typing import Any

import pytest

import alphaapollo.workflows.resources as resources_module
from alphaapollo.reasoning.robotics.methods.agentic import EVALUATION_TOOL_IDS
from alphaapollo.reasoning.runtime.external.agents._codex import (
    subscription as codex_subscription_module,
)
from alphaapollo.workflows.config import (
    ConfigError,
    compose_config_mapping,
    parse_run_config,
)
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
        "ALPHAAPOLLO_CODEX_RELEASE_MANIFEST": str(tmp_path / "codex-release.json"),
        "ALPHAAPOLLO_CODEX_RELEASE_ROOT": str(tmp_path / "codex-release"),
        "ALPHAAPOLLO_CODEX_PROVIDER_BASE_URL": "http://127.0.0.1:8001/v1",
        "CODEX_API_KEY": "host-only-test-secret",
        "ALPHAAPOLLO_CODEX_AUTH_FILE": str(tmp_path / "host-codex" / "auth.json"),
        "ALPHAAPOLLO_PERCEPTION_ENDPOINT": "http://127.0.0.1:8003/mcp",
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


def test_pi_dry_run_selects_the_configured_default_leaf_without_native_agent_settings(
    prepared_build: Path,
    tmp_path: Path,
) -> None:
    env = _environment(prepared_build, tmp_path)
    env.pop("ALPHAAPOLLO_AGENT_BASE_URL")
    env.pop("ALPHAAPOLLO_AGENT_MODEL")

    completed = subprocess.run(
        ["bash", str(SCRIPT), "--agent-runtime", "pi", "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "libero_openpi_pi05_pi_agentic.yaml" in completed.stdout
    assert "ALPHAAPOLLO_AGENT_BASE_URL" not in completed.stderr
    assert "ALPHAAPOLLO_AGENT_MODEL" not in completed.stderr


def test_codex_api_key_dry_run_selects_and_parses_the_closed_reviewed_leaf(
    prepared_build: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _environment(prepared_build, tmp_path)
    env.pop("ALPHAAPOLLO_AGENT_BASE_URL")
    env.pop("ALPHAAPOLLO_AGENT_MODEL")
    completed = subprocess.run(
        ["bash", str(SCRIPT), "--agent-runtime", "codex", "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "libero_openpi_pi05_codex_agentic.yaml" in completed.stdout
    assert "ALPHAAPOLLO_AGENT_BASE_URL" not in completed.stderr
    assert "ALPHAAPOLLO_AGENT_MODEL" not in completed.stderr

    argv = shlex.split(completed.stdout)
    raw = _composed(argv, prepared_build, tmp_path, monkeypatch)
    monkeypatch.setattr(
        resources_module,
        "_probe_external_session",
        lambda *_args, **_kwargs: None,
    )
    config_path = Path(argv[argv.index("--config") + 1])
    config = parse_run_config(raw, base_dir=config_path.parent.resolve())
    resources_module.validate_composition_config(config)

    runtime = config.runtimes["robot_agent"]
    assert runtime.options["agent"] == "codex"
    assert runtime.options["tools"] == EVALUATION_TOOL_IDS
    assert runtime.options["session"]["auth_mode"] == "api_key"
    assert runtime.options["session"]["provider"] == {
        "base_url": "http://127.0.0.1:8001/v1",
        "api_key_env": "CODEX_API_KEY",
        "endpoint_identity": "openai-responses-v1",
        "request_timeout_s": 300,
    }
    assert runtime.options["launcher"] == {
        "type": "bubblewrap",
        "options": {
            "bwrap": "bwrap",
            "network": "none",
            "max_output_bytes": 64 * 1024 * 1024,
        },
    }
    assert config.driver is not None
    assert config.driver.options["perception"] == {
        "type": "mcp",
        "options": {
            "endpoint": "http://127.0.0.1:8003/mcp",
            "provider": "sam3-hf",
            "model": "facebook/sam3",
            "timeout_s": 30,
        },
    }


def test_codex_subscription_selects_its_leaf_without_reading_api_key_inputs(
    prepared_build: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _environment(prepared_build, tmp_path)
    env.pop("ALPHAAPOLLO_AGENT_BASE_URL")
    env.pop("ALPHAAPOLLO_AGENT_MODEL")
    env.pop("ALPHAAPOLLO_CODEX_PROVIDER_BASE_URL")
    env.pop("CODEX_API_KEY")

    completed = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--agent-runtime",
            "codex",
            "--codex-auth",
            "subscription",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "libero_openpi_pi05_codex_agentic_subscription.yaml" in completed.stdout
    assert "ALPHAAPOLLO_CODEX_PROVIDER_BASE_URL" not in completed.stderr
    assert "CODEX_API_KEY" not in completed.stderr
    argv = shlex.split(completed.stdout)
    raw = _composed(argv, prepared_build, tmp_path, monkeypatch)
    monkeypatch.setattr(
        resources_module,
        "_probe_external_session",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        codex_subscription_module,
        "probe_subscription_auth_file",
        lambda *_args, **_kwargs: None,
    )
    config_path = Path(argv[argv.index("--config") + 1])
    config = parse_run_config(raw, base_dir=config_path.parent.resolve())
    resources_module.validate_composition_config(config)

    runtime = config.runtimes["robot_agent"]
    assert runtime.options["session"]["auth_mode"] == "subscription"
    assert runtime.options["session"]["provider"] == {
        "credential_source": "codex_auth_file",
        "auth_file": str(tmp_path / "host-codex" / "auth.json"),
        "endpoint_identity": "chatgpt-codex-responses-v1",
        "request_timeout_s": 300,
    }
    assert runtime.options["launcher"]["type"] == "bubblewrap"


@pytest.mark.parametrize(
    "name",
    (
        "ALPHAAPOLLO_CODEX_RELEASE_MANIFEST",
        "ALPHAAPOLLO_CODEX_RELEASE_ROOT",
        "ALPHAAPOLLO_PERCEPTION_ENDPOINT",
    ),
)
@pytest.mark.parametrize("codex_auth", ("api_key", "subscription"))
def test_both_codex_auth_modes_require_common_host_inputs_even_for_dry_run(
    prepared_build: Path,
    tmp_path: Path,
    name: str,
    codex_auth: str,
) -> None:
    env = _environment(prepared_build, tmp_path)
    env.pop(name)

    completed = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--agent-runtime",
            "codex",
            "--codex-auth",
            codex_auth,
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert completed.returncode == 2
    assert f"{name} is required for --agent-runtime codex" in completed.stderr


@pytest.mark.parametrize(
    ("codex_auth", "name"),
    (
        ("api_key", "ALPHAAPOLLO_CODEX_PROVIDER_BASE_URL"),
        ("api_key", "CODEX_API_KEY"),
        ("subscription", "ALPHAAPOLLO_CODEX_AUTH_FILE"),
    ),
)
def test_each_codex_auth_mode_requires_only_its_credential_inputs(
    prepared_build: Path,
    tmp_path: Path,
    codex_auth: str,
    name: str,
) -> None:
    env = _environment(prepared_build, tmp_path)
    env.pop(name)

    completed = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--agent-runtime",
            "codex",
            "--codex-auth",
            codex_auth,
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert completed.returncode == 2
    assert f"{name} is required for --codex-auth {codex_auth}" in completed.stderr


@pytest.mark.parametrize(
    "arguments",
    [
        ("--tools", "vla_act,finish"),
        ("--perception-endpoint", "http://127.0.0.1:8003/mcp"),
        ("--perception-provider", "sam3-hf"),
        ("--perception-model", "facebook/sam3"),
    ],
)
def test_codex_runtime_rejects_tool_and_perception_overrides(
    prepared_build: Path,
    tmp_path: Path,
    arguments: tuple[str, ...],
) -> None:
    completed = _run(
        prepared_build,
        tmp_path,
        "--agent-runtime",
        "codex",
        "--dry-run",
        *arguments,
    )

    assert completed.returncode == 2
    assert "--tools and --perception-* are fixed for --agent-runtime codex" in completed.stderr


@pytest.mark.parametrize("codex_auth", ("api_key", "subscription"))
def test_codex_real_run_refuses_an_unavailable_bubblewrap_in_both_auth_modes(
    prepared_build: Path,
    tmp_path: Path,
    codex_auth: str,
) -> None:
    env = _environment(prepared_build, tmp_path)
    missing = tmp_path / "missing-bwrap"
    env["ALPHAAPOLLO_BWRAP"] = str(missing)

    completed = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--agent-runtime",
            "codex",
            "--codex-auth",
            codex_auth,
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert completed.returncode == 2
    assert "ALPHAAPOLLO_BWRAP must name an executable Bubblewrap" in completed.stderr
    assert str(missing) in completed.stderr


def test_subscription_remote_openpi_dry_run_stays_based_on_the_subscription_leaf(
    prepared_build: Path,
    tmp_path: Path,
) -> None:
    env = _environment(prepared_build, tmp_path)
    env.pop("ALPHAAPOLLO_CODEX_PROVIDER_BASE_URL")
    env.pop("CODEX_API_KEY")

    completed = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--agent-runtime",
            "codex",
            "--codex-auth",
            "subscription",
            "--openpi",
            "remote",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "from libero_openpi_pi05_codex_agentic_subscription.yaml" in completed.stderr
    assert (
        ".run_libero_libero_openpi_pi05_codex_agentic_subscription_external.yaml"
        in completed.stdout
    )


def test_real_codex_startup_summary_records_the_selected_auth_mode_without_secrets(
    prepared_build: Path,
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for executable in ("bwrap", "python"):
        path = fake_bin / executable
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(0o755)
    env = _environment(prepared_build, tmp_path)
    env["PATH"] = f"{fake_bin}:/usr/bin:/bin"
    env["ALPHAAPOLLO_BWRAP"] = str(fake_bin / "bwrap")
    env.pop("ALPHAAPOLLO_CODEX_PROVIDER_BASE_URL")
    env.pop("CODEX_API_KEY")

    completed = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--agent-runtime",
            "codex",
            "--codex-auth",
            "subscription",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "agent_runtime=codex codex_auth=subscription" in completed.stdout
    assert env["ALPHAAPOLLO_CODEX_AUTH_FILE"] not in completed.stdout
    assert "host-only-test-secret" not in completed.stdout


def test_codex_auth_rejects_unknown_public_values(
    prepared_build: Path,
    tmp_path: Path,
) -> None:
    completed = _run(
        prepared_build,
        tmp_path,
        "--agent-runtime",
        "codex",
        "--codex-auth",
        "chatgptAuthTokens",
        "--dry-run",
    )

    assert completed.returncode == 2
    assert "--codex-auth must be 'api_key' or 'subscription'" in completed.stderr


@pytest.mark.parametrize(
    "arguments",
    (
        ("--agent-runtime", "alphaapollo"),
        ("--agent-runtime", "pi"),
        ("--driver", "direct"),
    ),
)
def test_codex_auth_is_rejected_outside_the_native_codex_agent_route(
    prepared_build: Path,
    tmp_path: Path,
    arguments: tuple[str, ...],
) -> None:
    completed = _run(
        prepared_build,
        tmp_path,
        *arguments,
        "--codex-auth",
        "subscription",
        "--dry-run",
    )

    assert completed.returncode == 2
    assert (
        "--codex-auth is valid only with --driver agent --agent-runtime codex" in completed.stderr
    )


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
    assert "--tools and --perception-* are fixed for --agent-runtime pi" in completed.stderr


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
    "--codex-auth",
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
