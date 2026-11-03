"""Preserve old Hydra relative-path anchors at legacy command entry points."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any


def legacy_config_paths(argv: Sequence[str], module_directory: Path) -> list[str]:
    """Resolve only explicit relative config paths against the original module."""
    result = list(argv)
    for index, argument in enumerate(result):
        if argument in {"--config-path", "-cp"}:
            if index + 1 < len(result):
                result[index + 1] = _absolute_config_path(result[index + 1], module_directory)
        else:
            for prefix in ("--config-path=", "-cp="):
                if argument.startswith(prefix):
                    result[index] = prefix + _absolute_config_path(
                        argument[len(prefix) :], module_directory
                    )
    return result


def _absolute_config_path(value: str, module_directory: Path) -> str:
    if not value or value.startswith("pkg://") or Path(value).is_absolute():
        return value
    return str((module_directory / value).resolve())


def invoke_hydra(command: Callable[[], Any], module_directory: Path) -> Any:
    """Keep parsing and execution in Core, restoring caller argv on every exit."""
    original = sys.argv
    sys.argv = legacy_config_paths(original, module_directory)
    try:
        return command()
    finally:
        sys.argv = original
