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

"""Project location-free method, workspace, VLA, and memory identities."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from alphaapollo.records.values import _thaw_json
from alphaapollo.workflows.config import ConfigError, MemoryConfig, _jsonable
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _AgentMethodSpec,
    _checks_locate_service,
    _is_vla_direct_routing,
    _robotics_workflow_digest,
    _shared_vla_deployment,
    _WorkflowMethodSpec,
)
from alphaapollo.workflows.setup.robotics._methods.workspace import _workspace_identity

if TYPE_CHECKING:
    from alphaapollo.workflows.setup.robotics.config import RoboticsRunConfig

_EXTERNAL_SAMPLING_DEFAULTS: dict[str, Any] = {
    "temperature": None,
    "max_tokens": None,
    "top_p": None,
    "seed": None,
    "tool_choice": None,
}


def _grounded_grasp_identity(tool_ids: Sequence[str]) -> dict[str, Any]:
    """Mark simulator-depth grants as an ablation outside the compliant main setting."""

    if "back_project" not in tool_ids:
        return {}
    return {
        "grounded_grasp_ablation": {
            "tools": ["back_project"],
            "observation": "simulator_metric_depth",
        }
    }


def _vla_service_identity(
    config: RoboticsRunConfig, reported: Mapping[str, Any] | None
) -> Mapping[str, Any]:
    """The checkpoint and serving code behind vla_act, never where they run."""

    if _shared_vla_deployment(config) is not None:
        if reported is None:
            raise ValueError("a shared VLA service needs the identity it reported at run start")
        return {"lifecycle": "external", **reported}
    if reported is not None:
        raise ValueError("only a shared (external) VLA service reports an identity at run start")
    deployment = config.deployment
    if deployment is not None and deployment.type == "robodojo_native":
        # A run-owned service per episode: the adapter checks this digest at every start.
        return {
            "lifecycle": "managed",
            "checkpoint_sha256": deployment.options["checkpoint_sha256"],
        }
    source = deployment if deployment is not None else config.policy
    return {"lifecycle": "other", "type": None if source is None else source.type}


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
        "outcome_projection": "controller_v1",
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


def _generation_and_sampling_identity(
    spec: _AgentMethodSpec,
    runtime_options: Mapping[str, Any],
    raw_runtime_options: Mapping[str, Any],
    *,
    pi_configured_default: bool,
    pi_runner_version: str | None,
) -> tuple[dict[str, Any], dict[str, Any], Any, Mapping[str, Any] | None]:
    runtime_resource = spec.runtime
    raw_session = raw_runtime_options.get("session", {})
    sampling = runtime_options.get("sampling", {})
    session: Mapping[str, Any] | None = None
    if pi_configured_default:
        if pi_runner_version is None:
            raise RuntimeError("external Pi runner version was not resolved")
        session = _thaw_json(spec.runtime_spec.session_options)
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
                "post_termination_grace_s": runtime_options["post_termination_grace_s"],
                "reasoning": "provider_default",
            },
        }
        image_history_messages = session["image_history_messages"]
        sampling_identity: dict[str, Any] = {
            **_EXTERNAL_SAMPLING_DEFAULTS,
            "reasoning": "provider_default",
        }
    elif runtime_resource.type == "external":
        session = _thaw_json(spec.runtime_spec.session_options)
        generation_identity = {
            "type": "external",
            "agent": runtime_options["agent"],
            "model": session["model"],
            "provider": session.get("provider"),
            "identity_verified": False,
            "model_selection": "explicit",
            "config": {
                "session_timeout_s": session["timeout_s"],
                "post_termination_grace_s": runtime_options["post_termination_grace_s"],
                "thinking": session.get("thinking"),
                "context_limit": session.get("context_limit"),
                "compaction": session.get("compaction"),
                "sandbox": session["sandbox"] if runtime_options["agent"] == "codex" else None,
                "session_config_sha256": _robotics_workflow_digest(raw_session),
            },
        }
        image_history_messages = session.get("image_history_messages")
        sampling_identity = {
            **_EXTERNAL_SAMPLING_DEFAULTS,
            "reasoning": raw_session.get("thinking", "provider_default"),
        }
        if runtime_options["agent"] in ("pi", "codex_via_pi"):
            sampling_identity.update(session.get("sampling") or {})
        if runtime_options["agent"] == "codex_app_server":
            generation_identity["config"].update(
                sandbox=session["sandbox"],
                reasoning_effort=session["reasoning_effort"],
                max_continuations=session["max_continuations"],
                network_retries=session["network_retries"],
                prompt_role="developer",
                observation_history="episode_files_v1",
            )
            sampling_identity["reasoning"] = session["reasoning_effort"]
        if runtime_options["agent"] in ("claude_code", "agy"):
            sampling_identity["reasoning"] = session.get("effort") or "provider_default"
    else:
        generation_backend = spec.runtime_spec.backend
        assert generation_backend is not None
        generation_options = generation_backend.options
        if generation_backend.type == "openai_compatible":
            generation_identity = {
                "type": "openai_compatible",
                "model": runtime_options["model"],
                "identity_verified": False,
                "config": {
                    "max_retries": generation_options["max_retries"],
                    "transient_retries": generation_options.get("transient_retries", 0),
                    "timeout": generation_options["timeout"],
                    "return_token_ids": generation_options["return_token_ids"],
                    **(
                        {"context_limit": generation_options["context_limit"]}
                        if generation_options.get("context_limit") is not None
                        else {}
                    ),
                },
            }
        elif generation_backend.type == "codex_subscription":
            generation_identity = {
                "type": "codex_subscription",
                "model": runtime_options["model"],
                "identity_verified": False,
                "config": {
                    "timeout_s": generation_options["timeout_s"],
                    "max_retries": generation_options["max_retries"],
                    "max_concurrency": generation_options["max_concurrency"],
                    "reasoning_effort": generation_options["reasoning_effort"],
                },
            }
        elif generation_backend.type == "fake":
            generation_identity = {
                "type": "fake",
                "model": runtime_options["model"],
                "identity_verified": True,
                "config": {
                    "fixture_sha256": _robotics_workflow_digest(
                        raw_runtime_options["backend"].get("options", {})
                    ),
                },
            }
        else:
            raise ConfigError(
                "robotics method identity does not support generation backend "
                f"{generation_backend.type!r}"
            )
        image_history_messages = runtime_options.get("image_history_messages")
        sampling_identity = {
            "temperature": sampling["temperature"],
            "max_tokens": sampling["max_tokens"],
            "top_p": sampling["top_p"],
            "seed": sampling["seed"],
            "tool_choice": sampling["tool_choice"],
            **(
                {"provider_options": _thaw_json(sampling["provider_options"])}
                if sampling.get("provider_options")
                else {}
            ),
        }
    if runtime_resource.type == "external":
        # Top-level Runtime behavior is not covered by the raw session digest.
        # Keep workspace locations and retention policy out of method identity.
        generation_identity["config"].update(
            concurrency=runtime_options["concurrency"],
            reuse_workspace=runtime_options["reuse_workspace"],
            reuse_session=runtime_options["reuse_session"],
            environment_mode=runtime_options["environment_mode"],
            tool_result_feedback=runtime_options["tool_result_feedback"],
        )
    return generation_identity, sampling_identity, image_history_messages, session


def _agent_method_identity(
    config: RoboticsRunConfig,
    *,
    spec: _AgentMethodSpec,
    pi_configured_default: bool,
    pi_runner_version: str | None,
    locate_service_identity: Mapping[str, str] | None = None,
    vla_service_identity: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]:
    """Record method-affecting options without deployment locations or credentials.

    ``locate_service_identity`` is what a single-view locate service reported at
    ``/health`` (model, weight and code digests); it is required with the locate
    service of a v1 single-view toolset (v0 single view records none, as before).
    ``vla_service_identity`` is what a shared VLA service reported at run start
    (checkpoint digest, policy config, serving code); it is required with a vla_act
    toolset on a shared (external) deployment.
    """

    runtime_resource = spec.runtime
    runtime_options = _thaw_json(spec.runtime_spec.options)
    raw_runtime_options = _thaw_json(runtime_resource.options)
    generation_identity, sampling_identity, image_history_messages, session = (
        _generation_and_sampling_identity(
            spec,
            runtime_options,
            raw_runtime_options,
            pi_configured_default=pi_configured_default,
            pi_runner_version=pi_runner_version,
        )
    )
    method_identity: dict[str, Any] = {
        "driver": "agent",
        "runtime_type": runtime_resource.type,
        "model": runtime_options["model"],
        "system_prompt_digest": hashlib.sha256(spec.system_prompt.encode("utf-8")).hexdigest(),
        "tools": list(spec.capabilities.tool_ids),
        "max_turns": spec.runtime_max_turns,
        "max_vla_actions": spec.max_vla_actions,
        "tool_timeout_s": spec.tool_timeout_s,
        "image_history_messages": image_history_messages,
        "sampling": sampling_identity,
        "generation_backend": generation_identity,
    }
    if spec.min_vla_actions is not None:
        method_identity["min_vla_actions"] = spec.min_vla_actions
    if spec.idle_fallback is not None:
        method_identity["idle_fallback"] = {
            "protocol": "public_idle_vla_handoff.v1",
            "max_idle_turns": spec.idle_fallback.max_idle_turns,
            "min_steps_per_turn": spec.idle_fallback.min_steps_per_turn,
        }
    if spec.vla_stall_policy is not None:
        method_identity["vla_stall_policy"] = {
            "protocol": "public_ee_no_motion.v1",
            "window_replans": spec.vla_stall_policy.window_replans,
            "min_ee_motion_m": spec.vla_stall_policy.min_ee_motion_m,
        }
    if config.evaluation_profile.benchmark == "robodojo":
        from alphaapollo.domains.robotics.robodojo_requirements import RETRIEVED

        method_identity["planner_task_text"] = {
            "source": "official_detailed_instruction",
            "fallback_snapshot": RETRIEVED,
        }
    if spec.action_feedback:
        method_identity["action_feedback"] = {"protocol": "public_action_feedback.v1"}
    if spec.prompt_layers is not None:
        from alphaapollo.domains.robotics.prompt_layers import identity

        method_identity["prompt_layers"] = identity(spec.prompt_layers)
    if spec.require_original_vla_instruction:
        method_identity["require_original_vla_instruction"] = True
        if config.evaluation_profile.benchmark == "robodojo":
            method_identity["vla_task_text"] = "native_short_instruction_diagnostic"
    if spec.vla_action_receipts:
        method_identity["vla_action_receipts"] = True
    if spec.public_time_budget:
        method_identity["public_time_budget"] = True
    method_identity.update(_grounded_grasp_identity(spec.capabilities.tool_ids))
    if spec.toolset is not None:
        from alphaapollo.domains.robotics.tools.default_toolset import toolset_identity

        method_identity["toolset"] = toolset_identity(
            spec.toolset,
            general_tools=bool(spec.capabilities.workspace_tool_ids),
            skills=spec.toolset_skills,
        )
    if spec.model_image_format is not None:
        # How the toolset's images reach the model: part of what the model sees.
        method_identity["model_image_format"] = spec.model_image_format
    if spec.locate_service is not None and _checks_locate_service(spec.toolset):
        # The model and code that answer single-view locate, not where they run.
        if locate_service_identity is None:
            raise ValueError("a locate service needs the identity its /health reported")
        method_identity["locate_service"] = dict(locate_service_identity)
    if spec.toolset is not None:
        from alphaapollo.domains.robotics.tools import default_toolset

        vla_direct_routing = _is_vla_direct_routing(spec)
        if spec.toolset in default_toolset.VLA_TOOLSET_IDS:
            # The toolset's own vla_act bound, and the policy that answers it.
            method_identity["max_vla_actions"] = default_toolset.VLA_MAX_ACTIONS
            method_identity["vla_service"] = _vla_service_identity(config, vla_service_identity)
        elif vla_direct_routing and (
            vla_service_identity is not None
            or config.deployment is not None
            or config.policy is not None
        ):
            method_identity["vla_service"] = _vla_service_identity(config, vla_service_identity)
        elif vla_service_identity is not None:
            raise ValueError("a VLA service identity is only recorded with a vla_act toolset")
    if spec.workflow_control is not None:
        method_identity["workflow_control"] = spec.workflow_control.identity()
    if spec.physical_form_routing is not None:
        method_identity["physical_form_routing"] = spec.physical_form_routing.identity()
    if spec.task_requirements:
        method_identity["task_requirements"] = {
            name: list(lines) for name, lines in spec.task_requirements.items()
        }
    if spec.vla_review:
        method_identity["control_protocol"] = {
            "name": "gpt6_vla_review_v1",
            "candidate_horizon": config.evaluation_profile.prediction_horizon,
            "max_vla_steps": 15,
            "max_correction_steps": 5,
            "candidate_reuse": False,
            "preview": (
                "controller_targets_or_mobile_commands"
                if config.evaluation_profile.benchmark == "robocasa"
                else "controller_targets"
            ),
        }
    if config.deployment is None and config.policy is None:
        method_identity["max_vla_actions"] = None
        if "control_arm" in spec.capabilities.tool_ids:
            method_identity["policy_mode"] = "gpt_direct"
    if spec.image_frame is not None:
        method_identity["image_frame"] = spec.image_frame
    if spec.workspace is not None:
        method_identity["workspace"] = _workspace_identity(spec)
    if pi_configured_default:
        assert session is not None
        method_identity.update(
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
    perception = spec.capabilities.perception
    perception_identity = perception.identity() if perception is not None else None
    if perception_identity is not None:
        method_identity["perception"] = perception_identity
    memory_identity = _robotics_memory_identity(config.memory)
    if memory_identity is not None:
        method_identity["memory"] = memory_identity
    return method_identity


def _workflow_method_identity(
    config: RoboticsRunConfig,
    *,
    spec: _WorkflowMethodSpec,
    runtime_identities: Mapping[str, Any],
    workflow_replica_index: int | None,
    pi_configured_default: bool,
    pi_runner_version: str | None,
    locate_service_identity: Mapping[str, str] | None,
    vla_service_identity: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Assemble the run manifest identity for single-Agent or multi-role Workflow methods."""

    workflow = spec.workflow
    workflow_digest = {
        "name": workflow.name,
        "config_sha256": _robotics_workflow_digest(_jsonable(workflow.config)),
    }
    if spec.single_agent is not None:
        method_identity = dict(
            _agent_method_identity(
                config,
                spec=spec.single_agent,
                pi_configured_default=pi_configured_default,
                pi_runner_version=pi_runner_version,
                locate_service_identity=locate_service_identity,
                vla_service_identity=vla_service_identity,
            )
        )
        method_identity.update(
            orchestration="workflow",
            workflow=workflow_digest,
            turn_budget_unit="agent_turns",
        )
        return method_identity
    tool_ids = spec.capabilities.tool_ids
    perception = spec.capabilities.perception
    method_identity = {
        "driver": "agent",
        "orchestration": "workflow",
        "workflow": workflow_digest,
        "runtimes": runtime_identities,
        "verifiers_sha256": _robotics_workflow_digest(_jsonable(config.verifiers)),
        "max_turns": spec.max_turns,
        "turn_budget_unit": "environment_turns",
        "max_vla_actions": spec.max_vla_actions,
        "tool_timeout_s": spec.tool_timeout_s,
        "tools": list(tool_ids),
        **_grounded_grasp_identity(tool_ids),
    }
    if spec.prompt_layers is not None:
        from alphaapollo.domains.robotics.prompt_layers import identity

        method_identity["prompt_layers"] = identity(spec.prompt_layers)
    perception_identity = perception.identity() if perception is not None else None
    if perception_identity is not None:
        method_identity["perception"] = perception_identity
    memory_identity = _robotics_memory_identity(config.memory)
    if memory_identity is not None:
        method_identity["memory"] = memory_identity
    if workflow_replica_index is not None:
        method_identity["ensemble_replica_index"] = workflow_replica_index
    return method_identity
