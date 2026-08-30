# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Closed launcher selection for CLI-backed external agents."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.reasoning.runtime.external.cli import CliRunner
from alphaapollo.reasoning.runtime.external.launchers.podman import PodmanCliRunner

__all__ = ["available_launchers", "build_cli_runner"]

_LAUNCHERS = ("host", "podman")
_PODMAN_OPTIONS = frozenset(
    {
        "image",
        "network",
        "host_loopback",
        "pass_env",
        "memory_bytes",
        "cpus",
        "pids_limit",
        "control_timeout_s",
        "max_output_bytes",
    }
)


def available_launchers() -> tuple[str, ...]:
    """Names accepted by :func:`build_cli_runner`."""

    return _LAUNCHERS


def build_cli_runner(value: Mapping[str, Any] | None) -> CliRunner | None:
    """Build one shared runner from a closed launcher document.

    Omitting ``launcher`` and selecting ``host`` are deliberately identical:
    both preserve the existing local subprocess path. Selecting Podman never
    falls back to that path if Podman or the configured image is unavailable.
    """

    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("launcher must be a mapping")
    unknown = set(value) - {"type", "options"}
    if unknown:
        raise ValueError(f"launcher has unknown keys: {sorted(unknown)}")
    launcher_type = value.get("type")
    if launcher_type not in _LAUNCHERS:
        raise ValueError(f"launcher.type must be one of {list(_LAUNCHERS)}, got {launcher_type!r}")
    options = value.get("options", {})
    if not isinstance(options, Mapping):
        raise TypeError("launcher.options must be a mapping")
    if launcher_type == "host":
        if options:
            raise ValueError("launcher.type 'host' does not accept options")
        return None

    unknown_options = set(options) - _PODMAN_OPTIONS
    if unknown_options:
        raise ValueError(f"podman launcher has unknown options: {sorted(unknown_options)}")
    if "image" not in options:
        raise ValueError("podman launcher requires options.image")
    pass_env = options.get("pass_env", ())
    if isinstance(pass_env, (str, bytes)) or not isinstance(pass_env, Sequence):
        raise TypeError("podman launcher options.pass_env must be a sequence of names")
    return PodmanCliRunner(
        image=options["image"],
        network=options.get("network", False),
        host_loopback=options.get("host_loopback", False),
        pass_env=tuple(pass_env),
        memory_bytes=options.get("memory_bytes"),
        cpus=options.get("cpus"),
        pids_limit=options.get("pids_limit", 256),
        control_timeout_s=options.get("control_timeout_s", 5.0),
        max_output_bytes=options.get("max_output_bytes", 64 * 1024 * 1024),
    )
