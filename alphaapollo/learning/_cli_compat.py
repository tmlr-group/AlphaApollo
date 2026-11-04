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


def legacy_off_policy_overrides(argv: Sequence[str]) -> list[str]:
    """Translate old training keys only for the canonical packaged recipes."""
    custom = any(
        item in {"--config-path", "-cp", "--config-dir", "-cd"}
        or item.startswith(("--config-path=", "-cp=", "--config-dir=", "-cd="))
        for item in argv
    )
    if custom:
        return list(argv)
    result = []
    for item in argv:
        prefix = item[: len(item) - len(item.lstrip("+~"))]
        value = item[len(prefix) :]
        for key in ("off_policy_algo", "dpo"):
            old = "alphaapollo." + key
            if value.startswith((old + "=", old + ".")):
                value = "alphahebe." + value[len("alphaapollo.") :]
                break
        result.append(prefix + value)
    return result


def invoke_hydra(
    command: Callable[[], Any],
    module_directory: Path,
    *,
    transform: Callable[[Sequence[str]], list[str]] | None = None,
) -> Any:
    """Keep parsing and execution in Core, restoring caller argv on every exit."""
    original = sys.argv
    sys.argv = legacy_config_paths(original, module_directory)
    if transform is not None:
        sys.argv = transform(sys.argv)
    try:
        return command()
    finally:
        sys.argv = original
