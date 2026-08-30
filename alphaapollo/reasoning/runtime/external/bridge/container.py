# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Project host-side bridge declarations into one agent container."""

from __future__ import annotations

import json
import os
import stat
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from ipaddress import ip_address
from pathlib import Path
from typing import Any
from urllib.parse import SplitResult, urlsplit, urlunsplit

from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
    BRIDGE_MODULE,
    BRIDGE_SERVER_NAME,
)

__all__ = [
    "CONTAINER_ENVIRONMENT",
    "CONTAINER_ENVIRONMENT_SOCKET",
    "CONTAINER_HOST",
    "CONTAINER_PI_EXTENSION",
    "CONTAINER_WORKSPACE",
    "ContainerInvocation",
    "project_container_invocation",
    "validate_container_environment_endpoint",
]

CONTAINER_WORKSPACE = "/workspace"
CONTAINER_HOST = "host.containers.internal"
CONTAINER_ENVIRONMENT = "ALPHAAPOLLO_EXTERNAL_CONTAINER"
_ENVIRONMENT_SOCKET_FILE = ".alphaapollo-environment.sock"
CONTAINER_ENVIRONMENT_SOCKET = f"{CONTAINER_WORKSPACE}/{_ENVIRONMENT_SOCKET_FILE}"
CONTAINER_PI_EXTENSION = "/opt/alphaapollo/bridges/pi_extension.ts"

# These values are authored by AlphaApollo sessions, not operator credentials.
# They bypass the configurable credential allowlist but are still enumerated --
# no prefix wildcard can accidentally forward unrelated host state.
_BRIDGE_ENV_NAMES = frozenset(
    {
        "ALPHAAPOLLO_MCP_SERVERS",
        "ALPHAAPOLLO_INITIAL_CONTENT_PATH",
        "ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES",
    }
)
_ENDPOINT_FILE = ".alphaapollo-environment.json"
_PI_EXTENSION = Path(__file__).with_name("pi_extension.ts").resolve()
# The container projection targets the host's IPv4 loopback gateway. Other
# loopback addresses, including IPv6 ::1, are not reachable through that
# contract and must fail before the launcher starts a container.
_PROJECTABLE_LOOPBACK_IPS = frozenset({ip_address("127.0.0.1")})
_ENDPOINT_SCHEMES = frozenset({"http", "https", "ws", "wss"})


@dataclass(frozen=True, slots=True)
class ContainerInvocation:
    """Container-visible argv and the exact host environment forwarded to it."""

    argv: tuple[str, ...]
    environment: Mapping[str, str]
    forwarded_env: tuple[str, ...]


def project_container_invocation(
    argv: Sequence[str],
    env: Mapping[str, str] | None,
    *,
    workspace: Path,
    pass_env: Sequence[str],
    host_loopback: bool = False,
) -> ContainerInvocation:
    """Translate workspace paths and loopback endpoints without touching prompt text."""

    workspace = workspace.resolve()
    source = os.environ if env is None else env
    selected_names = tuple(
        dict.fromkeys(
            [name for name in pass_env if name in source]
            + [name for name in sorted(_BRIDGE_ENV_NAMES) if name in source]
        )
    )
    projected_env = {
        name: _project_string(
            source[name],
            workspace=workspace,
            host_loopback=host_loopback,
        )
        for name in selected_names
    }
    projected_argv = tuple(
        _project_argument(
            argument,
            workspace=workspace,
            host_loopback=host_loopback,
        )
        for argument in argv
    )
    return ContainerInvocation(projected_argv, projected_env, selected_names)


def validate_container_environment_endpoint(workspace: Path) -> None:
    """Require a container-capable Runtime Environment descriptor when present."""

    workspace = workspace.resolve()
    path = workspace / _ENDPOINT_FILE
    if not path.exists():
        return
    try:
        endpoint = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("Runtime Environment bridge descriptor is invalid") from exc
    container_path = endpoint.get("container_unix_path") if isinstance(endpoint, Mapping) else None
    token = endpoint.get("token") if isinstance(endpoint, Mapping) else None
    if container_path != CONTAINER_ENVIRONMENT_SOCKET or not isinstance(token, str) or not token:
        raise RuntimeError("Runtime Environment bridge has no container-visible Unix socket")
    socket_path = workspace / _ENVIRONMENT_SOCKET_FILE
    try:
        socket_stat = socket_path.lstat()
    except OSError as exc:
        raise RuntimeError("Runtime Environment bridge Unix socket is unavailable") from exc
    if not stat.S_ISSOCK(socket_stat.st_mode):
        raise RuntimeError("Runtime Environment bridge path is not a Unix socket")
    if stat.S_IMODE(socket_stat.st_mode) != 0o600:
        raise RuntimeError("Runtime Environment bridge Unix socket must have mode 0600")
    get_effective_uid = getattr(os, "geteuid", None)
    if get_effective_uid is not None and socket_stat.st_uid != get_effective_uid():
        raise RuntimeError("Runtime Environment bridge Unix socket has the wrong owner")


def _project_argument(value: str, *, workspace: Path, host_loopback: bool) -> str:
    direct = _project_string(
        value,
        workspace=workspace,
        host_loopback=host_loopback,
    )
    if direct != value:
        return direct
    if "=" not in value:
        return value
    key, encoded = value.split("=", 1)
    try:
        decoded = json.loads(encoded)
    except json.JSONDecodeError:
        return value
    if key == f"mcp_servers.{BRIDGE_SERVER_NAME}.command" and decoded == sys.executable:
        decoded = "python3"
    else:
        decoded = _project_value(
            decoded,
            workspace=workspace,
            host_loopback=host_loopback,
        )
    return f"{key}={json.dumps(decoded, separators=(',', ':'))}"


def _project_string(value: str, *, workspace: Path, host_loopback: bool = False) -> str:
    path = Path(value)
    if path.is_absolute():
        try:
            if path.resolve() == _PI_EXTENSION:
                return CONTAINER_PI_EXTENSION
        except OSError:
            pass
        try:
            relative = path.resolve().relative_to(workspace)
        except (OSError, ValueError):
            pass
        else:
            return str(Path(CONTAINER_WORKSPACE, relative))

    endpoint = _project_endpoint(value, host_loopback=host_loopback)
    if endpoint != value:
        return endpoint
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        return value
    projected = _project_value(
        decoded,
        workspace=workspace,
        host_loopback=host_loopback,
    )
    if projected == decoded:
        return value
    return json.dumps(projected, sort_keys=True, separators=(",", ":"))


def _project_value(value: Any, *, workspace: Path, host_loopback: bool) -> Any:
    if isinstance(value, str):
        return _project_string(
            value,
            workspace=workspace,
            host_loopback=host_loopback,
        )
    if isinstance(value, list):
        return [
            _project_value(
                item,
                workspace=workspace,
                host_loopback=host_loopback,
            )
            for item in value
        ]
    if isinstance(value, Mapping):
        projected = {
            str(key): _project_value(
                item,
                workspace=workspace,
                host_loopback=host_loopback,
            )
            for key, item in value.items()
        }
        # AlphaApollo's host declaration deliberately uses sys.executable. Its
        # container image contract supplies python3 on PATH instead.
        args = projected.get("args")
        if (
            projected.get("command") == sys.executable
            and isinstance(args, list)
            and len(args) >= 2
            and args[:2] == ["-m", BRIDGE_MODULE]
        ):
            projected["command"] = "python3"
        return projected
    return value


def _loopback_kind(hostname: str | None) -> str | None:
    """Classify a URL host: ``None``, projectable, or unsupported loopback."""

    if hostname is None:
        return None
    if hostname == "localhost":
        return "projectable"
    try:
        address = ip_address(hostname)
    except ValueError:
        return None
    # Python 3.10 does not classify IPv4-mapped IPv6 loopback addresses as
    # loopback, while newer Python releases do. Keep the launcher contract
    # stable across every supported interpreter and reject the IPv6 spelling
    # below rather than letting it target the container's own loopback.
    mapped = getattr(address, "ipv4_mapped", None)
    if not address.is_loopback and not (mapped is not None and mapped.is_loopback):
        return None
    return "projectable" if address in _PROJECTABLE_LOOPBACK_IPS else "unsupported"


def _project_endpoint(value: str, *, host_loopback: bool) -> str:
    try:
        endpoint = urlsplit(value)
    except ValueError:
        return value
    if endpoint.scheme not in _ENDPOINT_SCHEMES:
        return value
    loopback = _loopback_kind(endpoint.hostname)
    if loopback is None:
        return value
    if loopback == "unsupported":
        # The launcher projects only the host's IPv4 127.0.0.1 gateway;
        # enabling host_loopback cannot make another loopback address reachable.
        raise ValueError(
            f"loopback endpoint host {endpoint.hostname!r} is not reachable from a "
            "container; bind the service on 127.0.0.1"
        )
    if not host_loopback:
        raise ValueError(
            "host-loopback endpoint requires podman launcher options.host_loopback=true"
        )
    userinfo = ""
    if endpoint.username is not None:
        userinfo = endpoint.username
        if endpoint.password is not None:
            userinfo += f":{endpoint.password}"
        userinfo += "@"
    port = f":{endpoint.port}" if endpoint.port is not None else ""
    projected = SplitResult(
        endpoint.scheme,
        f"{userinfo}{CONTAINER_HOST}{port}",
        endpoint.path,
        endpoint.query,
        endpoint.fragment,
    )
    return urlunsplit(projected)
