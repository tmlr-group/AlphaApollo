# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Validate and construct Robotics VLA and perception providers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.workflows.config import (
    ConfigError,
    _closed_options,
    _nested_resource,
    _non_empty_string,
    _thaw_json,
)


class _ScriptedVLAProvider:
    def __init__(
        self,
        actions: Sequence[Mapping[str, Any]],
        *,
        provider: str = "fake-vla",
        model: str | None = None,
    ) -> None:
        from alphaapollo.common.execution.robotics import RobotAction

        try:
            self._actions = tuple(RobotAction(**_thaw_json(action)) for action in actions)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"environment fake VLA actions are invalid: {exc}") from exc
        if not self._actions:
            raise ConfigError("environment fake VLA actions must not be empty")
        self._provider = _non_empty_string(provider, "environment fake VLA provider")
        self._model = model
        if model is not None:
            _non_empty_string(model, "environment fake VLA model")

    def predict(self, request: object) -> object:
        from alphaapollo.common.execution.tools.robotics import VLARequest
        from alphaapollo.common.generation.vla import VLAResult

        if not isinstance(request, VLARequest):
            raise TypeError("fake VLA provider expects VLARequest")
        return VLAResult(
            actions=self._actions[: request.max_actions],
            provider=self._provider,
            model=self._model,
        )

    def close(self) -> None:
        return None


class _ScriptedPerceptionProvider:
    def __init__(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        provider: str = "fake-perception",
        model: str | None = None,
    ) -> None:
        if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
            raise ConfigError("environment fake perception items must be a sequence")
        if any(not isinstance(item, Mapping) for item in items):
            raise ConfigError("environment fake perception items must contain mappings")
        self._items = tuple(dict(item) for item in items)
        self._provider = _non_empty_string(provider, "environment fake perception provider")
        self._model = model
        if model is not None:
            _non_empty_string(model, "environment fake perception model")

    def inspect(self, request: object) -> object:
        from alphaapollo.common.execution.tools.robotics import (
            PerceptionRequest,
            PerceptionResult,
        )

        if not isinstance(request, PerceptionRequest):
            raise TypeError("fake perception provider expects PerceptionRequest")
        return PerceptionResult(
            items=self._items,
            provider=self._provider,
            model=self._model,
        )

    def close(self) -> None:
        return None


def _fake_vla_provider(value: object) -> _ScriptedVLAProvider:
    resource = _nested_resource(value, where="environment.options.providers.vla")
    if resource.type != "fake":
        raise ConfigError("environment.options.providers.vla.type currently must be 'fake'")
    options = _closed_options(
        resource.options,
        allowed={"actions", "provider", "model"},
        required={"actions"},
        where="environment.options.providers.vla.options",
    )
    actions = options["actions"]
    if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence):
        raise ConfigError("environment.options.providers.vla.options.actions must be a sequence")
    if any(not isinstance(action, Mapping) for action in actions):
        raise ConfigError("environment fake VLA actions must contain mappings")
    return _ScriptedVLAProvider(
        actions,
        provider=options.get("provider", "fake-vla"),
        model=options.get("model"),
    )


def _fake_perception_provider(
    value: object,
    *,
    where: str = "environment.options.providers.perception",
) -> _ScriptedPerceptionProvider:
    resource = _nested_resource(value, where=where)
    if resource.type != "fake":
        raise ConfigError(f"{where}.type currently must be 'fake'")
    options = _closed_options(
        resource.options,
        allowed={"items", "provider", "model"},
        required=set(),
        where=f"{where}.options",
    )
    return _ScriptedPerceptionProvider(
        options.get("items", ()),
        provider=options.get("provider", "fake-perception"),
        model=options.get("model"),
    )


def _validate_robotics_provider(
    value: object,
    *,
    kind: str,
    where: str | None = None,
    require_model: bool = False,
) -> None:
    where = where or f"environment.options.providers.{kind}"
    resource = _nested_resource(value, where=where)
    if resource.type == "fake":
        if kind == "vla":
            _fake_vla_provider(value)
        else:
            _fake_perception_provider(value, where=where)
        return
    if resource.type != "mcp":
        raise ConfigError(f"{where}.type must be 'fake' or 'mcp', got {resource.type!r}")
    if kind == "vla":
        allowed = {"endpoint", "provider", "model", "tool_name", "timeout_s"}
        required = {"endpoint", "provider"}
    else:
        allowed = {
            "endpoint",
            "provider",
            "model",
            "segment_tool_name",
            "detect_tool_name",
            "timeout_s",
        }
        required = {"endpoint", "provider"}
    if require_model:
        required.add("model")
    options = _closed_options(
        resource.options,
        allowed=allowed,
        required=required,
        where=f"{where}.options",
    )
    for name in ("endpoint", "provider"):
        _non_empty_string(
            options[name],
            f"{where}.options.{name}",
        )
    if require_model or options.get("model") is not None:
        _non_empty_string(
            options["model"],
            f"{where}.options.model",
        )
    for name in ("tool_name", "segment_tool_name", "detect_tool_name"):
        if options.get(name) is not None:
            _non_empty_string(
                options[name],
                f"{where}.options.{name}",
            )
    timeout = options.get("timeout_s")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError(f"{where}.options.timeout_s must be finite and positive")


def _mcp_vla_provider(value: object) -> object:
    from alphaapollo.common.execution.tools.robotics.mcp import (
        MCPVLAProvider,
        StreamableHTTPMCPClient,
    )

    resource = _nested_resource(value, where="environment.options.providers.vla")
    if resource.type != "mcp":
        raise ConfigError("environment.options.providers.vla.type must be 'mcp'")
    options = _closed_options(
        resource.options,
        allowed={"endpoint", "provider", "model", "tool_name", "timeout_s"},
        required={"endpoint", "provider"},
        where="environment.options.providers.vla.options",
    )
    timeout = options.get("timeout_s")
    if timeout is None:
        timeout = 30.0
    client = StreamableHTTPMCPClient(options["endpoint"], default_timeout_s=timeout)
    try:
        return MCPVLAProvider(
            client,
            provider=options["provider"],
            model=options.get("model"),
            tool_name=options.get("tool_name", "vla_act"),
        )
    except BaseException:
        client.close()
        raise


def _mcp_perception_provider(
    value: object,
    *,
    where: str = "environment.options.providers.perception",
) -> object:
    from alphaapollo.common.execution.tools.robotics.mcp import (
        MCPPerceptionProvider,
        StreamableHTTPMCPClient,
    )

    resource = _nested_resource(value, where=where)
    if resource.type != "mcp":
        raise ConfigError(f"{where}.type must be 'mcp'")
    options = _closed_options(
        resource.options,
        allowed={
            "endpoint",
            "provider",
            "model",
            "segment_tool_name",
            "detect_tool_name",
            "timeout_s",
        },
        required={"endpoint", "provider"},
        where=f"{where}.options",
    )
    timeout = options.get("timeout_s")
    if timeout is None:
        timeout = 30.0
    client = StreamableHTTPMCPClient(options["endpoint"], default_timeout_s=timeout)
    try:
        return MCPPerceptionProvider(
            client,
            provider=options["provider"],
            model=options.get("model"),
            segment_tool_name=options.get("segment_tool_name", "segment"),
            detect_tool_name=options.get("detect_tool_name", "detect_objects"),
        )
    except BaseException:
        client.close()
        raise


def _robotics_vla_provider(value: object) -> object:
    resource = _nested_resource(value, where="environment.options.providers.vla")
    if resource.type == "fake":
        return _fake_vla_provider(value)
    if resource.type == "mcp":
        return _mcp_vla_provider(value)
    raise ConfigError(f"unsupported VLA provider type {resource.type!r}")


def _robotics_perception_provider(
    value: object,
    *,
    where: str = "environment.options.providers.perception",
) -> object:
    resource = _nested_resource(value, where=where)
    if resource.type == "fake":
        return _fake_perception_provider(value, where=where)
    if resource.type == "mcp":
        return _mcp_perception_provider(value, where=where)
    raise ConfigError(f"unsupported perception provider type {resource.type!r}")
