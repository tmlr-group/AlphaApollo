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

"""Validate and bind Robotics evaluation methods to shared execution resources."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.robotics.manifests import validate_location_free_identity
from alphaapollo.reasoning.robotics.methods.agentic import (
    PERCEPTION_TOOL_IDS,
    validate_evaluation_tool_ids,
)
from alphaapollo.workflows._resources import runtime as runtime_resources
from alphaapollo.workflows._resources import verifier as verifier_resources
from alphaapollo.workflows._robotics import providers
from alphaapollo.workflows.config import (
    ConfigError,
    MemoryConfig,
    ResourceConfig,
    RunConfig,
    _closed_options,
    _jsonable,
    _nested_resource,
    _non_empty_string,
    _non_empty_string_value,
    _positive_finite_number,
    _positive_int,
    _thaw_json,
)
from alphaapollo.workflows.memory.episode import build_robotics_episode_memory
from alphaapollo.workflows.records import Workflow

_PI_CONFIGURED_DEFAULT_LABEL = "pi-configured-default"
_PI_CONFIGURED_DEFAULT_TOOLS = ("vla_act", "finish")


def _uses_gpt6_review(model: str, tool_ids: Sequence[str]) -> bool:
    """Require an exact GPT-6 family identifier and both robot action grants.

    Provider aliases and substring matches do not identify the model. A model
    label such as ``not-gpt-6-astra`` or ``gpt-60`` must keep ordinary tool
    behavior, and a GPT-6 agent with only one action tool has no proposal/edit
    contract to activate.
    """
    return re.fullmatch(r"gpt-6(?:-[a-z0-9]+)*", model) is not None and {
        "control_arm",
        "vla_act",
    } <= set(tool_ids)


def _resolve_gpt6_policy(
    options: Mapping[str, Any], runtime: ResourceConfig, tools: Sequence[str]
) -> tuple[dict[str, Any], ResourceConfig, bool]:
    """Select the explicit GPT-6 recipe without changing other models' settings."""
    resolved = _thaw_json(options)
    runtime_options = _thaw_json(runtime.options)
    recipe = resolved.pop("gpt6_review", None)
    if recipe is not None:
        recipe = _closed_options(
            recipe,
            allowed={"system_prompt", "max_vla_actions", "reasoning_effort"},
            required={"system_prompt", "max_vla_actions", "reasoning_effort"},
            where="driver.options.gpt6_review",
        )
        _non_empty_string(recipe["system_prompt"], "driver.options.gpt6_review.system_prompt")
        if type(recipe["max_vla_actions"]) is not int or recipe["max_vla_actions"] != 15:
            raise ConfigError("driver.options.gpt6_review.max_vla_actions must be 15")
        if recipe["reasoning_effort"] not in ("low", "xhigh"):
            raise ConfigError("driver.options.gpt6_review.reasoning_effort must be low or xhigh")
    selected = _uses_gpt6_review(runtime_options["model"], tools)
    if not selected:
        return resolved, runtime, False
    if recipe is None:
        raise ConfigError("GPT-6 with both action tools requires driver.options.gpt6_review")
    if set(tools) != {"control_arm", "vla_act"}:
        raise ConfigError("GPT-6 review grants exactly control_arm and vla_act")
    if runtime.type != "external" or runtime_options.get("agent") != "codex_app_server":
        raise ConfigError("GPT-6 review requires the persistent codex_app_server runtime")
    session = runtime_options.setdefault("session", {})
    session["reasoning_effort"] = recipe["reasoning_effort"]
    resolved["system_prompt"] = recipe["system_prompt"]
    resolved["max_vla_actions"] = recipe["max_vla_actions"]
    return resolved, replace(runtime, options=runtime_options), True


def _validate_agent_method_options(config: RunConfig) -> None:
    """Validate a single-Agent method before any evaluation resource is acquired."""

    assert config.driver is not None
    driver_options = _closed_options(
        config.driver.options,
        allowed={
            "runtime",
            "system_prompt",
            "max_vla_actions",
            "tool_timeout_s",
            "perception",
            "image_frame",
            "gpt6_review",
        },
        required={"runtime", "system_prompt"},
        where="driver.options",
    )
    runtime_name = _non_empty_string_value(driver_options["runtime"], "driver.options.runtime")
    _non_empty_string(driver_options["system_prompt"], "driver.options.system_prompt")
    max_vla_actions = driver_options.get("max_vla_actions", 25)
    _positive_int(max_vla_actions, "driver.options.max_vla_actions")
    if max_vla_actions > 100:
        raise ConfigError("driver.options.max_vla_actions must be <= 100")
    tool_timeout = driver_options.get("tool_timeout_s")
    if tool_timeout is not None:
        _positive_finite_number(tool_timeout, "driver.options.tool_timeout_s")

    runtime = config.runtimes[runtime_name]
    if runtime.type not in {"alphaapollo", "external"}:
        raise ConfigError("robotics Agent runtime.type must be 'alphaapollo' or 'external'")
    runtime_resources._validate_runtime_resource(runtime_name, runtime)
    runtime_options = _thaw_json(runtime.options)
    tools = runtime_resources._configured_runtime_tools(runtime, where=f"runtime {runtime_name!r}")
    try:
        granted = validate_evaluation_tool_ids(tools)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"runtime {runtime_name!r}.options.tools is invalid: {exc}") from exc
    driver_options, runtime, gpt6_review = _resolve_gpt6_policy(driver_options, runtime, granted)
    if gpt6_review and not 1 <= config.evaluation_profile.prediction_horizon <= 50:
        raise ConfigError("GPT-6 review requires evaluation_profile.prediction_horizon in 1..50")
    runtime_options = _thaw_json(runtime.options)
    if gpt6_review and config.memory is not None:
        raise ConfigError(
            "GPT-6 review uses only current-episode history; remove cross-episode memory"
        )
    # Perception is an Agent-method capability, not a shared evaluation
    # service, so it is configured on the driver. Cross-check both directions
    # here rather than at construction: a grant with no provider would
    # otherwise fail at the first call, mid-episode.
    perception = driver_options.get("perception")
    image_frame = driver_options.get("image_frame", "upright")
    if image_frame not in {"upright", "libero_policy"}:
        raise ConfigError("driver.options.image_frame must be 'upright' or 'libero_policy'")
    if image_frame == "libero_policy" and config.evaluation_profile.benchmark not in {
        "libero",
        "liberopro",
    }:
        raise ConfigError("libero_policy feedback requires LIBERO or LIBERO-Pro")
    if image_frame == "libero_policy" and set(granted) - {
        "control_arm",
        "vla_act",
        "view_env_state",
        "finish",
    }:
        raise ConfigError("pixel-based tools require image_frame='upright'")
    if config.deployment is None and "vla_act" in granted:
        raise ConfigError("granting vla_act requires deployment")
    if config.deployment is None and "max_vla_actions" in driver_options:
        raise ConfigError("driver.options.max_vla_actions requires deployment")
    granted_perception = sorted(set(granted) & frozenset(PERCEPTION_TOOL_IDS))
    if granted_perception and perception is None:
        raise ConfigError(
            f"runtime {runtime_name!r}.options.tools grants {granted_perception}, which "
            "requires driver.options.perception"
        )
    if perception is not None:
        if not granted_perception:
            raise ConfigError(
                "driver.options.perception is configured but no perception tool is granted; "
                f"add one of {sorted(frozenset(PERCEPTION_TOOL_IDS))} to runtime "
                f"{runtime_name!r}.options.tools or remove the provider"
            )
        providers._validate_robotics_provider(
            perception,
            kind="perception",
            where="driver.options.perception",
            require_model=True,
        )
    if runtime.type == "external":
        configured_default = runtime_resources._uses_pi_configured_default(runtime_options)
        if runtime_options["model"] == _PI_CONFIGURED_DEFAULT_LABEL and not configured_default:
            raise ConfigError(
                "configured-default Pi robotics requires session.configured_default=true"
            )
        if not configured_default:
            if runtime_options["agent"] not in {"codex", "codex_app_server", "pi"}:
                raise ConfigError(
                    "external robotics requires agent 'codex', 'codex_app_server' or 'pi'"
                )
            if config.execution.scope != "diagnostic":
                raise ConfigError("external robotics runs are diagnostic-only")
            session = runtime_options.get("session", {})
            if session.get("model") != runtime_options["model"]:
                raise ConfigError("external robotics session.model must match runtime model")
            if runtime_options["agent"] == "pi" and not session.get("provider"):
                raise ConfigError("external Pi robotics requires session.provider")
            if runtime_options["agent"] == "codex_app_server":
                where = f"runtime {runtime_name!r}"
                runtime_resources._probe_external_session(
                    "codex_app_server",
                    runtime_resources._external_session_options(
                        runtime, granted, where=where, environment_backed=True
                    ),
                    where=f"{where}.options.session",
                )
            return
        if config.execution.scope != "diagnostic":
            raise ConfigError("configured-default Pi robotics runs are diagnostic-only")
        if runtime_options["agent"] != "pi":
            raise ConfigError("external robotics evaluation currently requires agent 'pi'")
        if not runtime_resources._uses_pi_configured_default(runtime_options):
            raise ConfigError(
                "external Pi robotics currently requires session.configured_default=true"
            )
        if runtime_options["model"] != _PI_CONFIGURED_DEFAULT_LABEL:
            raise ConfigError(
                "configured-default Pi robotics requires model 'pi-configured-default'"
            )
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
            raise ConfigError(
                "configured-default Pi robotics requires session.configured_default=true"
            )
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
        return
    sampling = runtime_options.get("sampling", {})
    if isinstance(sampling, Mapping) and sampling.get("provider_options"):
        raise ConfigError(
            "robotics Agent runtime sampling.provider_options must be empty so the resolved "
            "method identity cannot omit provider-specific result-affecting fields"
        )


def _validate_robotics_workflow_options(
    config: RunConfig, verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None]
) -> None:
    """Validate the capabilities the shared graph can use in one live episode."""

    assert config.workflow is not None and config.driver is not None
    options = _closed_options(
        config.driver.options,
        allowed={"max_turns", "max_vla_actions", "tool_timeout_s", "perception"},
        required={"max_turns"},
        where="driver.options",
    )
    _positive_int(options["max_turns"], "driver.options.max_turns")
    maximum = options.get("max_vla_actions", 25)
    _positive_int(maximum, "driver.options.max_vla_actions")
    if maximum > 100:
        raise ConfigError("driver.options.max_vla_actions must be <= 100")
    if options.get("tool_timeout_s") is not None:
        _positive_finite_number(options["tool_timeout_s"], "driver.options.tool_timeout_s")
    for name, runtime in config.runtimes.items():
        runtime_resources._validate_runtime_resource(name, runtime)
        if runtime.type == "external" and config.execution.scope != "diagnostic":
            raise ConfigError(
                "external robotics runs are diagnostic-only: the external agent owns "
                "model selection and sampling"
            )
    effective = Workflow.from_config(
        runtime_resources._effective_workflow_config(config, verifier_specs)
    )
    tools = {
        tool for step in effective.config.steps for tool in effective.get_role(step.role).tools
    }
    try:
        granted = validate_evaluation_tool_ids(sorted(tools))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Robotics Workflow tool grants are invalid: {exc}") from exc
    perception = options.get("perception")
    uses_perception = bool(set(granted).intersection(PERCEPTION_TOOL_IDS))
    if uses_perception != (perception is not None):
        raise ConfigError(
            "Robotics Workflow perception grants and driver.options.perception "
            "must be configured together"
        )
    if perception is not None:
        providers._validate_robotics_provider(
            perception, kind="perception", where="driver.options.perception", require_model=True
        )


def _fake_evaluation_method_spec(resource: ResourceConfig) -> tuple[str, object]:
    """Parse and validate the fake method once at the composition boundary."""

    from alphaapollo.common.execution.robotics import RobotAction
    from alphaapollo.reasoning.robotics import DriverDecision

    options = _closed_options(
        _thaw_json(resource.options),
        allowed={"actions", "stop_reason", "usage", "identity"},
        required={"identity"},
        where="driver.options",
    )
    identity = _non_empty_string_value(options["identity"], "driver.options.identity")
    raw_actions = options.get("actions", ())
    if isinstance(raw_actions, (str, bytes)) or not isinstance(raw_actions, Sequence):
        raise ConfigError("driver.options.actions must be a sequence")
    try:
        actions = tuple(
            RobotAction(
                kind=_non_empty_string_value(
                    item.get("kind"), f"driver.options.actions[{index}].kind"
                ),
                arguments=item.get("arguments", {}),
                provenance=item.get("provenance", {"provider": "fake-driver"}),
            )
            for index, item in enumerate(raw_actions)
            if isinstance(item, Mapping)
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid driver.options.actions: {exc}") from exc
    if len(actions) != len(raw_actions):
        raise ConfigError("driver.options.actions entries must be mappings")
    try:
        decision = DriverDecision(
            actions=actions,
            stop_reason=options.get("stop_reason"),
            usage=options.get("usage", {}),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid driver.options: {exc}") from exc
    return identity, decision


class _FakeEvaluationMethod:
    def __init__(self, decision: object) -> None:
        self._decision = decision

    def decide(self, _request: object) -> object:
        return self._decision

    def close(self) -> None:
        return None


def _build_fake_evaluation_method(resource: ResourceConfig) -> tuple[object, Mapping[str, Any]]:
    fixture_identity, decision = _fake_evaluation_method_spec(resource)
    evaluation_method = _FakeEvaluationMethod(decision)
    decision_identity = {
        "actions": [action.to_dict() for action in decision.actions],
        "stop_reason": (None if decision.stop_reason is None else decision.stop_reason.value),
        "usage": dict(decision.usage),
    }
    return evaluation_method, {
        "driver": "fake",
        "fixture": fixture_identity,
        "decision_sha256": hashlib.sha256(
            json.dumps(
                decision_identity,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
    }


def _probe_agent_runtime(config: RunConfig) -> tuple[bool, str | None]:
    """Resolve configured Pi identity before policy or simulator acquisition."""

    assert config.driver is not None
    pi_configured_default = False
    pi_runner_version: str | None = None
    if config.driver.type == "agent" and config.workflow is None:
        driver_options = _thaw_json(config.driver.options)
        runtime_resource = config.runtimes[driver_options["runtime"]]
        if runtime_resource.type == "external" and runtime_resources._uses_pi_configured_default(
            runtime_resource.options
        ):
            from alphaapollo.reasoning.runtime.external.agents.pi import (
                probe_pi_cli_version,
                probe_pi_configured_default,
            )

            runtime_options = _thaw_json(runtime_resource.options)
            pi_configured_default = runtime_resources._uses_pi_configured_default(runtime_options)
            try:
                pi_runner_version = probe_pi_cli_version()
                validate_location_free_identity(
                    pi_runner_version,
                    path="$.method.generation_backend.runner_version",
                )
                default_identity = probe_pi_configured_default()
                if default_identity.provider == "openai-codex":
                    raise ValueError("Pi's configured default provider cannot be openai-codex")
            except (RuntimeError, ValueError) as exc:
                raise ConfigError(
                    "external Pi robotics could not validate Pi's configured default"
                ) from exc
    return pi_configured_default, pi_runner_version


def _build_evaluation_method(
    config: RunConfig,
    *,
    root: Path | None,
    workflow_replica_index: int | None,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
    adapter: Any,
    load_artifact: Callable[..., bytes],
    owned: list[object],
    pi_configured_default: bool,
    pi_runner_version: str | None,
) -> tuple[object, Mapping[str, Any]]:
    """Assemble a method using already validated configuration and live policy."""

    assert config.driver is not None
    if config.driver.type == "direct":
        from alphaapollo.reasoning.robotics import DirectEvaluationMethod

        return DirectEvaluationMethod(adapter), {"driver": "direct"}
    if config.workflow is not None:
        return _build_robotics_workflow_method(
            config,
            root=root,
            workflow_replica_index=workflow_replica_index,
            verifier_specs=verifier_specs,
            adapter=adapter,
            load_artifact=load_artifact,
            owned=owned,
        )
    return _build_agent_method(
        config,
        root=root,
        adapter=adapter,
        load_artifact=load_artifact,
        owned=owned,
        pi_configured_default=pi_configured_default,
        pi_runner_version=pi_runner_version,
    )


def _build_agent_method(
    config: RunConfig,
    *,
    root: Path | None,
    adapter: Any,
    load_artifact: Callable[..., bytes],
    owned: list[object],
    pi_configured_default: bool,
    pi_runner_version: str | None,
) -> tuple[object, Mapping[str, Any]]:
    """Bind a single Agent to the Controller-owned Episode and shared Runtime."""

    assert config.driver is not None and config.evaluation_profile is not None
    profile = config.evaluation_profile
    from alphaapollo.common.execution.tools import ToolCatalog
    from alphaapollo.reasoning.robotics import (
        AgenticEvaluationMethod,
        RuntimeAgentEpisodeRunner,
    )

    options = _thaw_json(config.driver.options)
    runtime_name = options["runtime"]
    runtime_resource = config.runtimes[runtime_name]
    runtime_options = _thaw_json(runtime_resource.options)
    runtime_max_turns = (
        None if runtime_resource.type == "external" else int(runtime_options.get("max_turns", 6))
    )
    granted_tools = validate_evaluation_tool_ids(
        runtime_resources._configured_runtime_tools(
            runtime_resource, where=f"runtime {runtime_name!r}"
        )
    )
    options, runtime_resource, gpt6_review = _resolve_gpt6_policy(
        options, runtime_resource, granted_tools
    )
    runtime_options = _thaw_json(runtime_resource.options)
    # The provider owns a transport, so it is built before the runner
    # and registered for shutdown with the rest of the run's resources.
    perception_provider = None
    if options.get("perception") is not None:
        perception_provider = providers._robotics_perception_provider(
            options["perception"], where="driver.options.perception"
        )
        owned.append(perception_provider)
    bridge = RuntimeAgentEpisodeRunner(
        adapter=adapter,
        load_artifact=load_artifact,
        system_prompt=options["system_prompt"],
        image_frame=options.get("image_frame", "upright"),
        prediction_horizon=profile.prediction_horizon,
        replan_steps=profile.replan_steps,
        max_vla_actions=int(options.get("max_vla_actions", 25)),
        tool_timeout_s=(
            None if options.get("tool_timeout_s") is None else float(options["tool_timeout_s"])
        ),
        runtime_max_turns=runtime_max_turns,
        quarantine=None if adapter is None else adapter.quarantine,
        memory=build_robotics_episode_memory(config, root=root),
        tool_ids=granted_tools,
        perception_provider=perception_provider,
        gpt6_review=gpt6_review,
    )
    # Same tuple the Environment publishes, so the schema the model is
    # given is the schema the handler enforces.
    catalog = ToolCatalog(bridge.tool_specs())
    runtime, owned_generation_backend = runtime_resources._build_runtime(
        runtime_name,
        runtime_resource,
        environment_factory=bridge.environment_factory,
        verifier_formats={},
        tools=tuple(spec.to_openai_tool() for spec in catalog.list_specs()),
        tool_ids=granted_tools,
    )
    if owned_generation_backend is not None:
        owned.append(owned_generation_backend)
    owned.append(runtime)
    bridge.bind_runtime(runtime)
    evaluation_method = AgenticEvaluationMethod(bridge)
    method = _agent_method_identity(
        config,
        runtime_resource=runtime_resource,
        runtime_options=runtime_options,
        options=options,
        runtime_max_turns=runtime_max_turns,
        granted_tools=granted_tools,
        pi_configured_default=pi_configured_default,
        pi_runner_version=pi_runner_version,
        gpt6_review=gpt6_review,
    )
    return evaluation_method, method


def _agent_method_identity(
    config: RunConfig,
    *,
    runtime_resource: ResourceConfig,
    runtime_options: Mapping[str, Any],
    options: Mapping[str, Any],
    runtime_max_turns: int | None,
    granted_tools: tuple[str, ...],
    pi_configured_default: bool,
    pi_runner_version: str | None,
    gpt6_review: bool = False,
) -> Mapping[str, Any]:
    """Record method-affecting options without deployment locations or credentials."""

    sampling = dict(runtime_options.get("sampling", {}))
    if pi_configured_default:
        if pi_runner_version is None:
            raise RuntimeError("external Pi runner version was not resolved")
        session = dict(runtime_options.get("session", {}))
        generation_identity: dict[str, Any] = {
            "type": "external",
            "agent": "pi",
            "runner": "pi",
            "runner_version": pi_runner_version,
            "identity_verified": False,
            "model_selection": "pi_configured_default",
            "requested_model_label": runtime_options["model"],
            "config": {
                "session_timeout_s": session["timeout_s"],
                "post_termination_grace_s": runtime_options.get("post_termination_grace_s", 30),
                "reasoning": "provider_default",
            },
        }
        image_history_messages = session["image_history_messages"]
        sampling_identity = {
            "temperature": None,
            "max_tokens": None,
            "top_p": None,
            "seed": None,
            "tool_choice": None,
            "reasoning": "provider_default",
        }
    elif runtime_resource.type == "external":
        session = dict(runtime_options.get("session", {}))
        generation_identity = {
            "type": "external",
            "agent": runtime_options["agent"],
            "model": session["model"],
            "provider": session.get("provider"),
            "identity_verified": False,
            "model_selection": "explicit",
            "config": {
                "session_timeout_s": session.get("timeout_s", 600),
                "post_termination_grace_s": runtime_options.get("post_termination_grace_s", 30),
                "thinking": session.get("thinking"),
                "sandbox": session.get("sandbox", "read-only")
                if runtime_options["agent"] == "codex"
                else None,
                "session_config_sha256": hashlib.sha256(
                    json.dumps(session, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
            },
        }
        image_history_messages = session.get("image_history_messages")
        sampling_identity = {
            "temperature": None,
            "max_tokens": None,
            "top_p": None,
            "seed": None,
            "tool_choice": None,
            "reasoning": session.get("thinking", "provider_default"),
        }
        if runtime_options["agent"] == "codex_app_server":
            generation_identity["config"].update(
                sandbox=session.get("sandbox", "workspace-write"),
                reasoning_effort=session.get("reasoning_effort", "low"),
                max_continuations=session.get("max_continuations", 2),
                network_retries=session.get("network_retries", 3),
                prompt_role="developer",
                observation_history="episode_files_v1",
            )
            sampling_identity["reasoning"] = session.get("reasoning_effort", "low")
    else:
        generation_backend_config = runtime_options["backend"]
        generation_options = generation_backend_config.get("options", {})
        if generation_backend_config["type"] == "openai_compatible":
            generation_identity = {
                "type": "openai_compatible",
                "model": runtime_options["model"],
                "identity_verified": False,
                "config": {
                    "max_retries": generation_options.get("max_retries", 3),
                    "timeout": generation_options.get("timeout", 300),
                    "return_token_ids": generation_options.get("return_token_ids", False),
                },
            }
        else:
            generation_identity = {
                "type": "fake",
                "model": runtime_options["model"],
                "identity_verified": True,
                "config": {
                    "fixture_sha256": hashlib.sha256(
                        json.dumps(
                            generation_options,
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                    ).hexdigest(),
                },
            }
        image_history_messages = runtime_options.get("image_history_messages")
        sampling_identity = {
            "temperature": sampling.get("temperature", 0.6),
            "max_tokens": sampling.get("max_tokens", 4096),
            "top_p": sampling.get("top_p", 1.0),
            "seed": sampling.get("seed"),
            "tool_choice": sampling.get("tool_choice"),
        }
    method = {
        "driver": "agent",
        "runtime_type": runtime_resource.type,
        "model": runtime_options["model"],
        "system_prompt_digest": hashlib.sha256(
            options["system_prompt"].encode("utf-8")
        ).hexdigest(),
        "tools": list(granted_tools),
        "max_turns": runtime_max_turns,
        "max_vla_actions": int(options.get("max_vla_actions", 25)),
        "tool_timeout_s": options.get("tool_timeout_s"),
        "image_history_messages": image_history_messages,
        "sampling": sampling_identity,
        "generation_backend": generation_identity,
    }
    if gpt6_review:
        method["control_protocol"] = {
            "name": "gpt6_vla_review_v1",
            "candidate_horizon": config.evaluation_profile.prediction_horizon,
            "max_vla_steps": 15,
            "max_correction_steps": 5,
            "candidate_reuse": False,
            "preview": "controller_targets",
        }
    if config.deployment is None:
        method["max_vla_actions"] = None
        if "control_arm" in granted_tools:
            method["policy_mode"] = "gpt_direct"
    if "image_frame" in options:
        method["image_frame"] = options["image_frame"]
    if pi_configured_default:
        method.update(
            agent="pi",
            runner="pi",
            model_selection="pi_configured_default",
            requested_model_label=runtime_options["model"],
            identity_verified=False,
            session_timeout_s=session["timeout_s"],
        )
    # Memory changes what the model is shown, so two runs differing only
    # in it are not the same method. The key is added only when memory
    # is configured: before this route could reach memory at all, the
    # absent representation was no key, and every memory-off identity
    # has to keep it.
    # Perception changes what the model can see, so two runs differing
    # only in which service answered are not the same method. Recorded
    # location- and credential-free: the endpoint says where the run
    # happened, not what it was.
    perception_identity = _robotics_perception_identity(options.get("perception"))
    if perception_identity is not None:
        method["perception"] = perception_identity
    memory_identity = _robotics_memory_identity(config.memory)
    if memory_identity is not None:
        method["memory"] = memory_identity
    return method


def _build_robotics_workflow_method(
    config: RunConfig,
    *,
    root: Path | None = None,
    workflow_replica_index: int | None = None,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
    adapter: Any,
    load_artifact: Callable[..., bytes],
    owned: list[object],
) -> tuple[object, Mapping[str, Any]]:
    """Compose configured roles around one shared, controller-owned episode."""

    from alphaapollo.reasoning.robotics.methods.agentic import (
        AgenticEvaluationMethod,
        WorkflowAgentEpisodeRunner,
    )
    from alphaapollo.workflows._robotics.workflow import RoboticsWorkflowRuntime

    assert config.workflow is not None and config.driver is not None
    profile = config.evaluation_profile
    assert profile is not None
    options = _thaw_json(config.driver.options)
    workflow = Workflow.from_config(
        runtime_resources._effective_workflow_config(config, verifier_specs)
    )
    tool_ids = validate_evaluation_tool_ids(
        sorted(
            {tool for step in workflow.config.steps for tool in workflow.get_role(step.role).tools}
        )
    )
    perception_provider = None
    if options.get("perception") is not None:
        perception_provider = providers._robotics_perception_provider(
            options["perception"], where="driver.options.perception"
        )
        owned.append(perception_provider)
    bridge = WorkflowAgentEpisodeRunner(
        adapter=adapter,
        load_artifact=load_artifact,
        # Stage prompts are authored only by Workflow roles. This root prompt
        # is never sent to a model; the adapter invokes those roles instead.
        system_prompt="Robotics Workflow episode",
        prediction_horizon=profile.prediction_horizon,
        replan_steps=profile.replan_steps,
        max_vla_actions=options.get("max_vla_actions", 25),
        tool_timeout_s=options.get("tool_timeout_s"),
        runtime_max_turns=options["max_turns"],
        quarantine=adapter.quarantine,
        memory=build_robotics_episode_memory(config, root=root),
        tool_ids=tool_ids,
        perception_provider=perception_provider,
    )
    specs = {spec.tool_id: spec for spec in bridge.tool_specs()}
    runtimes: dict[str, Any] = {}
    formats = verifier_resources._fake_verifier_formats(verifier_specs)
    runtime_identities: dict[str, Any] = {}
    for name in sorted(runtime_resources._needed_runtime_keys(config, verifier_specs)):
        selected = runtime_resources._runtime_tool_ids(config, verifier_specs, name)
        runtime, backend = runtime_resources._build_runtime(
            name,
            config.runtimes[name],
            environment_factory=bridge.environment_factory,
            verifier_formats=formats.get(name, {}),
            tools=tuple(specs[tool].to_openai_tool() for tool in selected),
            tool_ids=selected,
        )
        owned.extend((backend, runtime))
        runtimes[name] = runtime
        runtime_config = _thaw_json(config.runtimes[name].options)
        external = config.runtimes[name].type == "external"
        if not external:
            generation = runtime_config["backend"]
            public_options = dict(generation.get("options", {}))
            for location in ("api_key", "base_url"):
                public_options.pop(location, None)
            runtime_config["backend"]["options"] = public_options
        runtime_identities[name] = {
            "type": config.runtimes[name].type,
            "model": runtime_config["model"],
            "identity_verified": not external and generation["type"] == "fake",
            "config_sha256": _robotics_workflow_digest(runtime_config),
            "tools": list(selected),
            "max_turns": None if external else runtime_config.get("max_turns", 6),
        }
        if external:
            session = runtime_config.get("session", {})
            runtime_identities[name].update(
                agent=runtime_config["agent"],
                sampling_controlled_by="external_agent",
                session_timeout_s=session.get("timeout_s", 600),
                post_termination_grace_s=runtime_config.get("post_termination_grace_s", 30),
            )
    graph_runtime = RoboticsWorkflowRuntime(
        workflow, bridge, runtimes, branch_index=workflow_replica_index
    )
    verifiers: dict[str, object] = {}
    for name, spec in verifier_specs.items():
        if spec is not None:
            effective_role = workflow.get_role(spec.role.id)
            spec = replace(spec, config=replace(spec.config, tools=effective_role.tools))
        verifier, dependencies = verifier_resources._build_verifier(
            config.verifiers[name], spec, graph_runtime.runtimes
        )
        owned.extend((*dependencies, verifier))
        verifiers[name] = verifier
    graph_runtime.bind_verifiers(verifiers)
    bridge.bind_runtime(graph_runtime)
    method: dict[str, Any] = {
        "driver": "agent",
        "orchestration": "workflow",
        "workflow": {
            "name": workflow.name,
            "config_sha256": _robotics_workflow_digest(_jsonable(workflow.config)),
        },
        "runtimes": runtime_identities,
        "verifiers_sha256": _robotics_workflow_digest(_jsonable(config.verifiers)),
        "max_turns": options["max_turns"],
        "turn_budget_unit": "environment_turns",
        "max_vla_actions": options.get("max_vla_actions", 25),
        "tool_timeout_s": options.get("tool_timeout_s"),
        "tools": list(tool_ids),
    }
    perception_identity = _robotics_perception_identity(options.get("perception"))
    if perception_identity is not None:
        method["perception"] = perception_identity
    memory_identity = _robotics_memory_identity(config.memory)
    if memory_identity is not None:
        method["memory"] = memory_identity
    if workflow_replica_index is not None:
        method["ensemble_replica_index"] = workflow_replica_index
    return AgenticEvaluationMethod(bridge), method


def _robotics_workflow_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _robotics_perception_identity(perception: object) -> dict[str, Any] | None:
    """Return the behavior-relevant perception identity for the run manifest.

    ``None`` when the Agent was granted no perception, so a perception-off
    method identity carries no perception key at all -- the absent
    representation stays what it was before this route could reach perception.

    Everything recorded here changes what the model is shown: which service
    type answered, the operator's public name for it, the model it claims to
    serve, the remote tool names actually called, and the deadline that decides
    whether a slow answer arrives at all. The endpoint is deliberately absent:
    it says where the run happened, not what it was, and the manifest is
    published evidence. ``identity_verified`` is false because nothing here is
    a content attestation of the served weights.
    """

    if perception is None:
        return None
    providers._validate_robotics_provider(
        perception,
        kind="perception",
        where="driver.options.perception",
        require_model=True,
    )
    resource = _nested_resource(perception, where="driver.options.perception")
    options = _thaw_json(resource.options)
    identity: dict[str, Any] = {
        "type": resource.type,
        "provider": options.get("provider"),
        "model": options.get("model"),
        "identity_verified": False,
        "config": {
            "segment_tool_name": options.get("segment_tool_name", "segment"),
            "detect_tool_name": options.get("detect_tool_name", "detect_objects"),
            "timeout_s": options.get("timeout_s"),
        },
    }
    if resource.type == "fake":
        # A fixture has no served model, so its identity is its content.
        identity["config"]["fixture_sha256"] = hashlib.sha256(
            json.dumps(options, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        identity["identity_verified"] = True
    return identity


def _robotics_memory_identity(memory: object) -> dict[str, Any] | None:
    """Return the behavior-relevant memory identity for the run manifest.

    ``None`` when memory is absent, so a memory-off method identity carries no
    memory key at all. Persistent backend configuration is reduced to a digest:
    it holds credentials and machine-local paths, and the manifest is published
    evidence, but two different stores are still two different identities.
    """

    if memory is None:
        return None
    if not isinstance(memory, MemoryConfig):
        raise ConfigError("run.memory must be a MemoryConfig")
    identity: dict[str, Any] = {
        "adapter": memory.adapter,
        "mode": memory.mode,
        "profile": memory.profile,
        "top_k": memory.top_k,
        "cross_run": memory.cross_run,
        "persistent_backend": memory.persistent_backend,
    }
    if memory.persistent_config is not None:
        identity["persistent_config_digest"] = hashlib.sha256(
            json.dumps(_jsonable(memory.persistent_config), sort_keys=True).encode("utf-8")
        ).hexdigest()
    return identity
