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

"""Validate Robotics VLA, review, idle/stall, and runtime policy constraints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

from alphaapollo.domains.robotics.tools.vla import MAX_ACTIONS_LIMIT, VLAStallPolicy
from alphaapollo.records._json import _thaw_json
from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    _closed_options,
    _positive_finite_number,
    _positive_int,
)
from alphaapollo.workflows.setup import runtime as runtime_resources
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _MAX_IDLE_MIN_STEPS,
    _MAX_IDLE_TURNS,
    _MAX_STALL_MOTION_M,
    _MAX_STALL_WINDOW,
    _PI_CONFIGURED_DEFAULT_LABEL,
    _PI_CONFIGURED_DEFAULT_TOOLS,
    _require_bool,
)

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.planning.methods._agentic.idle_fallback import (
        IdleFallbackPolicy,
    )
    from alphaapollo.workflows.setup.robotics.config import RoboticsRunConfig


def _require_non_review_vla_act(granted: Sequence[str], vla_review: bool, where: str) -> None:
    if "vla_act" not in granted:
        raise ConfigError(f"{where} requires vla_act")
    if vla_review:
        raise ConfigError(f"{where} is not supported with vla_review")


def _agent_limits(options: Mapping[str, Any]) -> tuple[int, int | float | None]:
    maximum = _positive_int(options.get("max_vla_actions", 25), "driver.options.max_vla_actions")
    if maximum > MAX_ACTIONS_LIMIT:
        raise ConfigError(f"driver.options.max_vla_actions must be <= {MAX_ACTIONS_LIMIT}")
    timeout = options.get("tool_timeout_s")
    if timeout is not None:
        _positive_finite_number(timeout, "driver.options.tool_timeout_s")
    return maximum, timeout


def _min_vla_actions(
    options: Mapping[str, Any], granted: Sequence[str], vla_review: bool, max_vla_actions: int
) -> int | None:
    """Validate the opt-in floor that raises small vla_act requests."""

    if "min_vla_actions" not in options:
        return None
    where = "driver.options.min_vla_actions"
    value = _positive_int(options["min_vla_actions"], where)
    if value > max_vla_actions:
        raise ConfigError(f"{where} must be <= driver.options.max_vla_actions")
    _require_non_review_vla_act(granted, vla_review, where)
    return value


def _idle_fallback(
    options: Mapping[str, Any], granted: Sequence[str], vla_review: bool
) -> IdleFallbackPolicy | None:
    """Validate the opt-in harness VLA handoff after consecutive idle Agent turns."""

    if "idle_fallback" not in options:
        return None
    where = "driver.options.idle_fallback"
    raw = _closed_options(
        options["idle_fallback"],
        allowed={"max_idle_turns", "min_steps_per_turn"},
        required={"max_idle_turns", "min_steps_per_turn"},
        where=where,
    )
    turns = _positive_int(raw["max_idle_turns"], f"{where}.max_idle_turns")
    if turns > _MAX_IDLE_TURNS:
        raise ConfigError(f"{where}.max_idle_turns must be <= {_MAX_IDLE_TURNS}")
    steps = _positive_int(raw["min_steps_per_turn"], f"{where}.min_steps_per_turn")
    if steps > _MAX_IDLE_MIN_STEPS:
        raise ConfigError(f"{where}.min_steps_per_turn must be <= {_MAX_IDLE_MIN_STEPS}")
    _require_non_review_vla_act(granted, vla_review, where)

    from alphaapollo.domains.robotics.planning.methods._agentic.idle_fallback import (
        IdleFallbackPolicy,
    )

    return IdleFallbackPolicy(max_idle_turns=turns, min_steps_per_turn=steps)


def _vla_stall_policy(
    options: Mapping[str, Any], granted: Sequence[str], vla_review: bool
) -> VLAStallPolicy | None:
    """Validate the opt-in public end-effector no-motion stop for vla_act."""

    if "vla_stall_policy" not in options:
        return None
    where = "driver.options.vla_stall_policy"
    raw = _closed_options(
        options["vla_stall_policy"],
        allowed={"window_replans", "min_ee_motion_m"},
        required={"window_replans", "min_ee_motion_m"},
        where=where,
    )
    window = _positive_int(raw["window_replans"], f"{where}.window_replans")
    if window > _MAX_STALL_WINDOW:
        raise ConfigError(f"{where}.window_replans must be <= {_MAX_STALL_WINDOW}")
    motion = _positive_finite_number(raw["min_ee_motion_m"], f"{where}.min_ee_motion_m")
    if motion > _MAX_STALL_MOTION_M:
        raise ConfigError(f"{where}.min_ee_motion_m must be <= {_MAX_STALL_MOTION_M}")
    _require_non_review_vla_act(granted, vla_review, where)
    return VLAStallPolicy(window_replans=window, min_ee_motion_m=motion)


def _resolve_review_policy(
    options: Mapping[str, Any], runtime: ResourceConfig, tools: Sequence[str]
) -> tuple[dict[str, Any], ResourceConfig, bool]:
    """Select the same explicit review contract for every planner model."""

    resolved = _thaw_json(options)
    if "gpt6_review" in resolved:
        raise ConfigError(
            "driver.options.gpt6_review was removed; use vla_review: true, "
            "system_prompt and max_vla_actions=15; set reasoning effort on the runtime session"
        )
    enabled = _require_bool(resolved.pop("vla_review", False), "driver.options.vla_review")
    if not enabled:
        return resolved, runtime, False
    if find_spec("alphaapollo.domains.robotics.tools.review") is None:
        raise ConfigError(
            "driver.options.vla_review is not included in this AlphaApollo distribution"
        )
    if set(tools) not in ({"control_arm", "vla_act"}, {"control_arm", "control_body", "vla_act"}):
        raise ConfigError("VLA review grants control_arm and vla_act, optionally control_body")
    if runtime.type == "external" and runtime.options.get("agent") not in {
        "pi",
        "codex_app_server",
    }:
        raise ConfigError("VLA review requires external pi or codex_app_server, or alphaapollo")
    if resolved.get("max_vla_actions") != 15:
        raise ConfigError("driver.options.vla_review requires max_vla_actions=15")
    return resolved, runtime, True


def _validate_external_agent_runtime(
    config: RoboticsRunConfig,
    *,
    runtime_name: str,
    runtime_options: Mapping[str, Any],
    runtime_spec: runtime_resources._ResolvedRuntime,
    granted: tuple[str, ...],
    configured_default: bool,
) -> None:
    """Validate diagnostic-only external agent runtime constraints."""

    if runtime_options["model"] == _PI_CONFIGURED_DEFAULT_LABEL and not configured_default:
        raise ConfigError("configured-default Pi robotics requires session.configured_default=true")
    if not configured_default:
        if runtime_options["agent"] not in {
            "agy",
            "claude_code",
            "codex",
            "codex_app_server",
            "pi",
            "served",
        }:
            raise ConfigError(
                "external robotics requires agent 'agy', 'claude_code', 'codex', "
                "'codex_app_server', 'pi' or 'served'"
            )
        if config.execution.scope != "diagnostic":
            raise ConfigError("external robotics runs are diagnostic-only")
        assert runtime_spec.session_options is not None
        if runtime_spec.session_options.get("model") is None:
            raise ConfigError(
                "external robotics requires an explicit model; "
                "configured-default selection is supported only for Pi"
            )
        session = runtime_options.get("session", {})
        if runtime_options["agent"] == "pi" and not session.get("provider"):
            raise ConfigError("external Pi robotics requires session.provider")
        return
    if config.execution.scope != "diagnostic":
        raise ConfigError("configured-default Pi robotics runs are diagnostic-only")
    if runtime_options["agent"] != "pi":
        raise ConfigError("external robotics evaluation currently requires agent 'pi'")
    if runtime_options["model"] != _PI_CONFIGURED_DEFAULT_LABEL:
        raise ConfigError("configured-default Pi robotics requires model 'pi-configured-default'")
    if runtime_options.get("concurrency", 1) != 1:
        raise ConfigError("configured-default Pi robotics runtime concurrency must be 1")
    if runtime_options.get("workspace_root") is not None:
        raise ConfigError("configured-default Pi robotics cannot set a custom workspace_root")
    if runtime_options.get("keep_workspaces", False):
        raise ConfigError("configured-default Pi robotics cannot keep task workspaces")
    if runtime_options.get("reuse_workspace", False):
        raise ConfigError("configured-default Pi robotics cannot reuse task workspaces")
    if granted != _PI_CONFIGURED_DEFAULT_TOOLS:
        raise ConfigError(
            "configured-default Pi robotics requires exactly the tools ['vla_act', 'finish']"
        )
    if config.memory is not None:
        raise ConfigError("configured-default Pi robotics cannot configure Agent memory")
    coverage = config.execution.coverage
    assert coverage is not None
    if (
        not isinstance(coverage.tasks, tuple)
        or len(coverage.tasks) != 1
        or not isinstance(coverage.rollouts, tuple)
        or len(coverage.rollouts) != 1
    ):
        raise ConfigError(
            "configured-default Pi robotics requires exactly one task and one rollout"
        )
    session = _closed_options(
        runtime_options.get("session", {}),
        allowed={"configured_default", "image_history_messages", "timeout_s"},
        required={"configured_default", "image_history_messages", "timeout_s"},
        where=f"runtime {runtime_name!r}.options.session",
    )
    if session["configured_default"] is not True:
        raise ConfigError("configured-default Pi robotics requires session.configured_default=true")
    _positive_finite_number(
        session["timeout_s"],
        f"runtime {runtime_name!r}.options.session.timeout_s",
    )
    _positive_int(
        session["image_history_messages"],
        f"runtime {runtime_name!r}.options.session.image_history_messages",
    )
    if session["image_history_messages"] != 2:
        raise ConfigError(
            "configured-default Pi robotics requires session.image_history_messages=2"
        )


def _validate_alphaapollo_provider_options(runtime_options: Mapping[str, Any]) -> None:
    """Validate persisted non-secret reasoning controls for AlphaApollo runtimes."""

    sampling = runtime_options.get("sampling", {})
    provider_options = sampling.get("provider_options", {})
    if not provider_options:
        return
    # Only non-secret, persisted reasoning controls are supported here.
    controls = _closed_options(
        provider_options,
        allowed={"reasoning_effort", "extra_body"},
        required=set(),
        where="robotics sampling.provider_options",
    )
    if controls.get("reasoning_effort") not in {None, "low", "medium", "high", "xhigh"}:
        raise ConfigError("robotics reasoning_effort is invalid")
    extra = _closed_options(
        controls.get("extra_body", {}),
        allowed={"chat_template_kwargs"},
        required=set(),
        where="robotics sampling.provider_options.extra_body",
    )
    template = _closed_options(
        extra.get("chat_template_kwargs", {}),
        allowed={"enable_thinking"},
        required=set(),
        where="robotics sampling.provider_options.extra_body.chat_template_kwargs",
    )
    if "enable_thinking" in template:
        _require_bool(template["enable_thinking"], "enable_thinking")
