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

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from alphaapollo.domains.robotics.runtime import RobotActionComponent, RobotActionLayout
from alphaapollo.records.values import _thaw_json
from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    _closed_options,
    _nested_resource,
    _non_empty_string,
)

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.tools.perception import PerceptionCapabilities


class _ScriptedVLAProvider:
    def __init__(
        self,
        actions: Sequence[Mapping[str, Any]],
        *,
        provider: str = "fake-vla",
        model: str | None = None,
    ) -> None:
        from alphaapollo.domains.robotics.runtime import RobotAction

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
        from alphaapollo.domains.robotics.policy import VLAResult
        from alphaapollo.domains.robotics.tools import VLARequest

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
        from alphaapollo.domains.robotics.tools import (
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
    resource = _nested_resource(value, where="policy")
    if resource.type != "fake":
        raise ConfigError("policy.type currently must be 'fake'")
    options = _closed_options(
        resource.options,
        allowed={"actions", "provider", "model"},
        required={"actions"},
        where="policy.options",
    )
    actions = options["actions"]
    if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence):
        raise ConfigError("policy.options.actions must be a sequence")
    if any(not isinstance(action, Mapping) for action in actions):
        raise ConfigError("environment fake VLA actions must contain mappings")
    return _ScriptedVLAProvider(
        actions,
        provider=options.get("provider", "fake-vla"),
        model=options.get("model"),
    )


@dataclass(frozen=True, slots=True)
class _PerceptionSpec:
    """Validated provider behavior, shared by construction and manifest projection."""

    resource: ResourceConfig
    provider: str
    model: str | None
    timeout_s: int | float
    segment_tool_name: str
    detect_tool_name: str
    capabilities: PerceptionCapabilities

    def build(self) -> object:
        options = self.resource.options
        if self.resource.type == "fake":
            return _ScriptedPerceptionProvider(
                _thaw_json(options.get("items", ())), provider=self.provider, model=self.model
            )
        from alphaapollo.domains.robotics.tools.mcp import (
            MCPPerceptionProvider,
            StreamableHTTPMCPClient,
        )

        client = StreamableHTTPMCPClient(options["endpoint"], default_timeout_s=self.timeout_s)
        try:
            return MCPPerceptionProvider(
                client,
                provider=self.provider,
                model=self.model,
                segment_tool_name=self.segment_tool_name,
                detect_tool_name=self.detect_tool_name,
            )
        except BaseException:
            client.close()
            raise

    def identity(self) -> dict[str, Any]:
        options = _thaw_json(self.resource.options)
        identity: dict[str, Any] = {
            "type": self.resource.type,
            # Retain the established sparse identity: omitted fixture provider
            # and timeout remain null, even though construction has defaults.
            "provider": options.get("provider"),
            "model": self.model,
            "identity_verified": False,
            "config": {
                "segment_tool_name": self.segment_tool_name,
                "detect_tool_name": self.detect_tool_name,
                "timeout_s": options.get("timeout_s"),
            },
        }
        if self.resource.type == "fake":
            identity["config"]["fixture_sha256"] = hashlib.sha256(
                json.dumps(options, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            identity["identity_verified"] = True
        if "capabilities" in options:
            # This records the operator's binding declaration, independently
            # of any fixture/model identity verification above.
            identity["declared_capabilities"] = self.capabilities.to_dict()
        return identity


def _perception_spec(
    value: object,
    *,
    where: str = "environment.options.providers.perception",
    require_model: bool = False,
    default_capabilities: PerceptionCapabilities | None = None,
) -> _PerceptionSpec:
    from alphaapollo.domains.robotics.tools.perception import PerceptionCapabilities

    if default_capabilities is None:
        default_capabilities = PerceptionCapabilities()
    if not isinstance(default_capabilities, PerceptionCapabilities):
        raise TypeError("default_capabilities must be PerceptionCapabilities")
    resource = _nested_resource(value, where=where)
    if resource.type == "fake":
        options = _closed_options(
            resource.options,
            allowed={"items", "provider", "model", "capabilities"},
            required=set(),
            where=f"{where}.options",
        )
        # The scripted provider also owns the fixture shape checks. It creates
        # no transport or resources and is safe during pure validation.
        fixture = _ScriptedPerceptionProvider(
            options.get("items", ()),
            provider=options.get("provider", "fake-perception"),
            model=options.get("model"),
        )
        return _PerceptionSpec(
            resource,
            fixture._provider,
            fixture._model,
            30.0,
            "segment",
            "detect_objects",
            _perception_capabilities(options, default_capabilities, where=where),
        )
    if resource.type != "mcp":
        raise ConfigError(f"{where}.type must be 'fake' or 'mcp', got {resource.type!r}")
    options = _closed_options(
        resource.options,
        allowed={
            "endpoint",
            "provider",
            "model",
            "segment_tool_name",
            "detect_tool_name",
            "timeout_s",
            "capabilities",
        },
        required={"endpoint", "provider", "model"} if require_model else {"endpoint", "provider"},
        where=f"{where}.options",
    )
    for name in ("endpoint", "provider"):
        _non_empty_string(options[name], f"{where}.options.{name}")
    if require_model or options.get("model") is not None:
        _non_empty_string(options["model"], f"{where}.options.model")
    for name in ("segment_tool_name", "detect_tool_name"):
        if options.get(name) is not None:
            _non_empty_string(options[name], f"{where}.options.{name}")
    timeout = options.get("timeout_s")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError(f"{where}.options.timeout_s must be finite and positive")
    return _PerceptionSpec(
        resource,
        options["provider"],
        options.get("model"),
        30.0 if timeout is None else timeout,
        options.get("segment_tool_name", "segment"),
        options.get("detect_tool_name", "detect_objects"),
        _perception_capabilities(options, default_capabilities, where=where),
    )


def _perception_capabilities(
    options: Mapping[str, Any], default: PerceptionCapabilities, *, where: str
) -> PerceptionCapabilities:
    if "capabilities" not in options:
        return default
    from alphaapollo.domains.robotics.tools.perception import PerceptionCapabilities

    declared = _closed_options(
        options["capabilities"],
        allowed={
            "point_prompts",
            "cameras",
            "default_camera",
            "metric_depth",
            "camera_calibration",
        },
        required=set(),
        where=f"{where}.options.capabilities",
    )
    try:
        return PerceptionCapabilities(**{**default.to_dict(), **declared})
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where}.options.capabilities: {exc}") from exc


def _validate_robotics_provider(
    value: object,
    *,
    kind: str,
    where: str | None = None,
    require_model: bool = False,
) -> None:
    where = where or ("policy" if kind == "vla" else "driver.options.perception")
    if kind == "perception":
        _perception_spec(value, where=where, require_model=require_model)
        return
    resource = _nested_resource(value, where=where)
    if resource.type == "fake":
        _fake_vla_provider(value)
        return
    if resource.type == "robodojo_openpi":
        _robodojo_vla_options(resource.options)
        return
    if resource.type != "mcp":
        raise ConfigError(f"{where}.type must be 'fake' or 'mcp', got {resource.type!r}")
    allowed = {"endpoint", "provider", "model", "tool_name", "timeout_s", "action_layout"}
    required = {"endpoint", "provider"}
    if require_model:
        required.add("model")
    options = _closed_options(
        resource.options,
        allowed=allowed,
        required=required,
        where=f"{where}.options",
    )
    _vla_action_layout(options, where=f"{where}.options.action_layout")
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
    if options.get("tool_name") is not None:
        _non_empty_string(options["tool_name"], f"{where}.options.tool_name")
    timeout = options.get("timeout_s")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError(f"{where}.options.timeout_s must be finite and positive")


def _vla_action_layout(
    options: Mapping[str, Any],
    *,
    where: str = "policy.options.action_layout",
) -> RobotActionLayout | None:
    """Parse an explicit service binding; never infer semantics from vector width."""

    if "action_layout" not in options:
        return None
    fields = {
        "layout_id",
        "action_kind",
        "controller_type",
        "control_mode",
        "components",
        "robot_ids",
        "end_effector_ids",
    }
    declared = _closed_options(
        options["action_layout"], allowed=fields | {"dimensions"}, required=fields, where=where
    )
    raw_components = declared["components"]
    if isinstance(raw_components, (str, bytes)) or not isinstance(raw_components, Sequence):
        raise ConfigError(f"{where}.components must be a sequence")
    components = []
    for index, raw in enumerate(raw_components):
        component_where = f"{where}.components[{index}]"
        component_fields = {"name", "width", "representation", "unit", "frame"}
        component = _closed_options(
            raw,
            allowed=component_fields | {"value_range"},
            required=component_fields,
            where=component_where,
        )
        value_range = component.get("value_range")
        if value_range is not None:
            if isinstance(value_range, (str, bytes)) or not isinstance(value_range, Sequence):
                raise ConfigError(f"{component_where}.value_range must be a two-value sequence")
            component = {**component, "value_range": tuple(value_range)}
        try:
            components.append(RobotActionComponent(**component))
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{component_where}: {exc}") from exc
    try:
        layout = RobotActionLayout(
            **{key: declared[key] for key in fields - {"components"}},
            components=components,
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where}: {exc}") from exc
    if "dimensions" in declared and (
        type(declared["dimensions"]) is not int or declared["dimensions"] != layout.dimensions
    ):
        raise ConfigError(f"{where}.dimensions must equal the sum of component widths")
    return layout


def _mcp_vla_provider(value: object) -> object:
    from alphaapollo.domains.robotics.tools.mcp import (
        MCPVLAProvider,
        StreamableHTTPMCPClient,
    )

    _validate_robotics_provider(value, kind="vla")
    resource = _nested_resource(value, where="policy")
    if resource.type != "mcp":
        raise ConfigError("policy.type must be 'mcp'")
    options = _closed_options(
        resource.options,
        allowed={"endpoint", "provider", "model", "tool_name", "timeout_s", "action_layout"},
        required={"endpoint", "provider"},
        where="policy.options",
    )
    action_layout = _vla_action_layout(options)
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
            action_layout=action_layout,
        )
    except BaseException:
        client.close()
        raise


def _robodojo_vla_options(value: object) -> dict:
    import re

    options = dict(
        _closed_options(
            value,
            allowed={"host", "port", "checkpoint_sha256", "startup_timeout_s"},
            required={"host", "port", "checkpoint_sha256"},
            where="policy.options",
        )
    )
    _non_empty_string(options["host"], "RoboDojo policy host")
    if type(options["port"]) is not int or not 1 <= options["port"] <= 65535:
        raise ConfigError("RoboDojo policy port must be in [1,65535]")
    digest = options["checkpoint_sha256"]
    if not isinstance(digest, str) or re.fullmatch("[0-9a-f]{64}", digest) is None:
        raise ConfigError("RoboDojo checkpoint_sha256 must be an explicit SHA256 digest")
    timeout = options.setdefault("startup_timeout_s", 30.0)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ConfigError("RoboDojo startup_timeout_s must be finite and positive")
    return options


class _RoboDojoPolicyConnection:
    """Own the native socket and expose complete chunks to the episode provider."""

    def __init__(self, options, load_artifact):
        from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import (
            RoboDojoOpenPIAdapter,
            connect_robodojo_policy,
        )

        if not callable(load_artifact):
            raise ConfigError("RoboDojo pi05 requires an artifact loader")
        self._closed = False
        self._policy = connect_robodojo_policy(
            host=options["host"],
            port=options["port"],
            startup_timeout_s=options["startup_timeout_s"],
        )
        try:
            self._adapter = RoboDojoOpenPIAdapter(
                policy=self._policy,
                load_artifact=load_artifact,
                checkpoint_sha256=options["checkpoint_sha256"],
            )
            self.action_layout = getattr(self._adapter, "action_layout", None)
        except BaseException:
            self.close()
            raise

    def infer(self, *, observation, prompt):
        if self._closed:
            raise RuntimeError("RoboDojo policy connection is closed")
        return self._adapter.infer(observation=observation, prompt=prompt)

    def close(self):
        # The pinned native client has no public close(), matching upstream Pi05Client.
        if not self._closed:
            self._closed = True
            self._policy._ws.close()


def _robotics_vla_provider(value: object) -> object:
    resource = _nested_resource(value, where="policy")
    if resource.type == "fake":
        return _fake_vla_provider(value)
    if resource.type == "mcp":
        return _mcp_vla_provider(value)
    raise ConfigError(f"unsupported VLA provider type {resource.type!r}")


class PolicyProviderAdapter:
    """Adapt an operator-owned provider to the controller's policy protocol."""

    allows_partial_chunks = True

    def __init__(self, provider, *, prediction_horizon):
        self.provider = provider
        self.prediction_horizon = prediction_horizon

    @property
    def action_layout(self):
        return getattr(self.provider, "action_layout", None)

    def infer(self, *, observation, prompt):
        from alphaapollo.domains.robotics.tools import VLARequest
        from alphaapollo.domains.robotics.tools.vla import PolicyPredictionError

        try:
            return self.provider.predict(
                VLARequest(prompt, observation, max_actions=self.prediction_horizon)
            )
        except TimeoutError:
            raise
        except Exception as exc:
            raise PolicyPredictionError(str(exc)) from exc

    def iter_infer(self, *, observation, prompt):
        """Use the public provider request/result contract over a harness connection."""
        from alphacore.generation.vla.result import VLAResult

        from alphaapollo.domains.robotics.runtime import RobotAction
        from alphaapollo.domains.robotics.tools import VLARequest

        response = yield VLARequest(
            prompt, observation, max_actions=self.prediction_horizon
        ).to_payload()
        return VLAResult(
            actions=tuple(RobotAction(**action) for action in response["robot_actions"]),
            provider=response["provider"],
            model=response.get("model"),
            metadata=response.get("metadata", {}),
        )
