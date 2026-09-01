# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Closed launcher selection for CLI-backed external agents."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.reasoning.runtime.external.cli import CliRunner
from alphaapollo.reasoning.runtime.external.launchers.bubblewrap import BubblewrapCliRunner
from alphaapollo.reasoning.runtime.external.launchers.podman import PodmanCliRunner

__all__ = ["available_launchers", "build_cli_runner"]

_LAUNCHERS = ("host", "bubblewrap", "podman")
_BUBBLEWRAP_OPTIONS = frozenset(
    {
        "runtime_assets",
        "network",
        "pass_env",
        "bwrap",
        "max_output_bytes",
    }
)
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
    both preserve the existing local subprocess path. Selecting Bubblewrap or
    Podman never falls back to that path if its isolation boundary is unavailable.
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

    if launcher_type == "bubblewrap":
        unknown_options = set(options) - _BUBBLEWRAP_OPTIONS
        if unknown_options:
            raise ValueError(f"bubblewrap launcher has unknown options: {sorted(unknown_options)}")
        runtime_assets = options.get("runtime_assets", {})
        if not isinstance(runtime_assets, Mapping):
            raise TypeError("bubblewrap launcher options.runtime_assets must be a mapping")
        pass_env = options.get("pass_env", ())
        if isinstance(pass_env, (str, bytes)) or not isinstance(pass_env, Sequence):
            raise TypeError("bubblewrap launcher options.pass_env must be a sequence of names")
        return BubblewrapCliRunner(
            runtime_assets=runtime_assets,
            network=options.get("network", "none"),
            pass_env=tuple(pass_env),
            bwrap=options.get("bwrap", "bwrap"),
            max_output_bytes=options.get("max_output_bytes", 64 * 1024 * 1024),
        )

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
