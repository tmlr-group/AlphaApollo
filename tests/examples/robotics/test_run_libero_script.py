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
    }


def _emit(prepared_build: Path, tmp_path: Path, *arguments: str) -> list[str]:
    """Return the argv the script would run, without running it."""

    completed = subprocess.run(
        ["bash", str(SCRIPT), "--dry-run", *arguments],
        capture_output=True,
        text=True,
        env=_environment(prepared_build, tmp_path),
        check=False,
    )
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
    )
    raw = _composed(argv, prepared_build, tmp_path, monkeypatch)
    assert "perception" not in raw["driver"]["options"]

    for override in _overrides(argv):
        _apply_override(raw, override)

    assert raw["driver"]["options"]["perception"] == {
        "type": "mcp",
        "options": {"endpoint": "http://127.0.0.1:8003/mcp", "provider": "sam3"},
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
    )
    raw = _composed(argv, prepared_build, tmp_path, monkeypatch)
    for override in _overrides(argv):
        try:
            _apply_override(raw, override)
        except ConfigError as error:  # pragma: no cover - the failure is the point
            pytest.fail(f"emitted override {override!r} does not apply: {error}")

    assert raw["execution"]["coverage"]["suites"] == ["libero_object"]
    assert raw["driver"]["options"]["perception"]["options"]["provider"] == "sam3-hf"


def test_a_perception_value_that_would_break_the_json_is_refused(
    prepared_build: Path,
    tmp_path: Path,
) -> None:
    """The override is JSON, so a quote would build a different mapping."""

    completed = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--dry-run",
            "--tools",
            "segment",
            "--perception-endpoint",
            'http://x/mcp"evil',
        ],
        capture_output=True,
        text=True,
        env=_environment(prepared_build, tmp_path),
        check=False,
    )

    assert completed.returncode == 2
    assert "quotes or backslashes" in completed.stderr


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
            ("--driver", "direct", "--perception-provider", "sam3-hf"),
            "--perception-provider applies only to --driver agent",
        ),
    ),
)
def test_an_explicit_perception_provider_is_never_silently_ignored(
    prepared_build: Path,
    tmp_path: Path,
    arguments: tuple[str, ...],
    message: str,
) -> None:
    completed = subprocess.run(
        ["bash", str(SCRIPT), "--dry-run", *arguments],
        capture_output=True,
        text=True,
        env=_environment(prepared_build, tmp_path),
        check=False,
    )

    assert completed.returncode == 2
    assert message in completed.stderr
