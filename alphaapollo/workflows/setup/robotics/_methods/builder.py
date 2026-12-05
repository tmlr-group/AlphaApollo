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

"""Build live Robotics evaluation methods, sessions, runtimes, and verifiers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from alphaapollo.records._json import _freeze_json_mapping, _thaw_json
from alphaapollo.tool_execution.tools.episode_workspace import EPISODE_SPECS
from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.setup import runtime as runtime_resources
from alphaapollo.workflows.setup import verifier as verifier_resources
from alphaapollo.workflows.setup.robotics import verification as robotics_verification
from alphaapollo.workflows.setup.robotics._methods.fixtures import _build_replay_evaluation_method
from alphaapollo.workflows.setup.robotics._methods.identity import _workflow_method_identity
from alphaapollo.workflows.setup.robotics._methods.specs import (
    _AgentMethodSpec,
    _checks_locate_service,
    _is_vla_direct_routing,
    _robotics_workflow_digest,
    _shared_vla_deployment,
    _WorkflowMethodSpec,
)
from alphaapollo.workflows.setup.robotics._methods.workspace import (
    workspace_pi_tools,
    workspace_shell_tools,
)

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.planning.controller import (
        InteractiveRoboticsEvaluationMethod,
        RoboticsEvaluationMethod,
    )
    from alphaapollo.workflows.setup.robotics.config import RoboticsRunConfig


def _with_conversation_header(runtime_spec: Any, toolset: str | None) -> Any:
    """The runtime a RoboDojo default-toolset method runs Pi with: the routing header on.

    Every default toolset (v0, v0.1 and v1 alike, so arms compared in one batch
    are served alike) sends ``X-Conversation-ID`` so a balancing gateway keeps an
    episode on one replica's prefix cache. Transport only: the option is added to
    the options the session is built from, never to the configuration the method
    and runtime identities (``session_config_sha256``) are computed from.
    """

    session = runtime_spec.session_options
    if (
        toolset is None
        or session is None
        or runtime_spec.options.get("agent") not in ("pi", "codex_via_pi")
    ):
        return runtime_spec
    return replace(
        runtime_spec,
        session_options=_freeze_json_mapping({**session, "conversation_header": True}, "session"),
    )


def _probe_agent_runtime(spec: _AgentMethodSpec | None) -> tuple[bool, str | None]:
    """Resolve configured Pi identity before policy or simulator acquisition."""

    pi_configured_default = False
    pi_runner_version: str | None = None
    if spec is not None and spec.pi_configured_default:
        from alphaapollo.domains.robotics.planning.manifests import validate_location_free_identity
        from alphaapollo.reasoning.agents.external.agents.pi import (
            probe_pi_cli_version,
            probe_pi_configured_default,
        )

        pi_configured_default = True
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


def _unwrap_robot_environment(env: Any) -> Any:
    """Locate the underlying ``RobotEnvironment`` inside finish/idle wrappers."""

    current = env
    for _ in range(6):
        if current is None:
            return None
        if hasattr(current, "configure_workflow_control"):
            return current
        current = getattr(current, "_environment", None)
    return None


def _build_evaluation_method(
    config: RoboticsRunConfig,
    *,
    method_spec: _WorkflowMethodSpec | None,
    root: Path | None,
    workflow_replica_index: int | None,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
    adapter: Any,
    load_artifact: Callable[..., bytes],
    owned: list[object],
    pi_configured_default: bool,
    pi_runner_version: str | None,
) -> tuple[RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod, Mapping[str, Any]]:
    """Assemble a method using already validated configuration and live policy."""

    assert config.driver is not None
    if config.driver.type == "replay":
        return _build_replay_evaluation_method(method_spec)
    if config.driver.type == "direct":
        from alphaapollo.domains.robotics.planning import DirectEvaluationMethod

        return DirectEvaluationMethod(adapter), {"driver": "direct"}
    assert isinstance(method_spec, _WorkflowMethodSpec)
    return _build_robotics_workflow_method(
        config,
        spec=method_spec,
        root=root,
        workflow_replica_index=workflow_replica_index,
        verifier_specs=verifier_specs,
        adapter=adapter,
        load_artifact=load_artifact,
        owned=owned,
        pi_configured_default=pi_configured_default,
        pi_runner_version=pi_runner_version,
    )


def _probe_external_services(
    config: RoboticsRunConfig, single_agent: _AgentMethodSpec | None, tool_ids: tuple[str, ...]
) -> tuple[Mapping[str, str] | None, dict[str, Any] | None, Mapping[str, Any] | None]:
    locate_service_identity = None
    if (
        single_agent is not None
        and single_agent.locate_service is not None
        and _checks_locate_service(single_agent.toolset)
    ):
        from alphaapollo.domains.robotics.tools.default_toolset import SingleViewClient

        # Before any episode: a run against a dead or malformed service does not start.
        locate_service_identity = SingleViewClient(single_agent.locate_service).health()
    vla_service = vla_service_identity = None
    shared_vla = _shared_vla_deployment(config)
    vla_direct_routing = _is_vla_direct_routing(single_agent)
    if (
        single_agent is not None
        and single_agent.toolset is not None
        and shared_vla is not None
        and ("vla_act" in tool_ids or vla_direct_routing)
    ):
        from alphaapollo.domains.robotics.policy.serving.robodojo import shared_policy_identity

        # Before any episode: a run against a dead or different VLA service does not start.
        vla_service_identity = shared_policy_identity(
            port=shared_vla["port"], checkpoint_sha256=shared_vla["checkpoint_sha256"]
        )
        if "vla_act" in tool_ids:
            vla_service = {
                "port": shared_vla["port"],
                "checkpoint_sha256": shared_vla["checkpoint_sha256"],
                "identity": vla_service_identity,
            }
    return locate_service_identity, vla_service, vla_service_identity


def _wrap_environment_factory(
    session: Any,
    single_agent: _AgentMethodSpec | None,
    *,
    adapter: Any,
    tool_ids: tuple[str, ...],
) -> Callable[[Any], Any]:
    environment_factory = session.environment_factory
    if single_agent is None or (
        single_agent.workflow_control is None and single_agent.physical_form_routing is None
    ):
        return environment_factory
    wf_control_cfg = single_agent.workflow_control
    pf_routing_cfg = single_agent.physical_form_routing
    vla_available = (
        adapter is not None
        if (pf_routing_cfg is not None and pf_routing_cfg.mode == "vla_direct")
        else (adapter is not None or "vla_act" in tool_ids)
    )

    def _configured_environment_factory(task: Any) -> Any:
        env = session.environment_factory(task)
        robot = _unwrap_robot_environment(env)
        if robot is not None:
            if wf_control_cfg is not None:
                robot.configure_workflow_control(wf_control_cfg)
            if pf_routing_cfg is not None:
                robot.configure_physical_form_routing(pf_routing_cfg, vla_available=vla_available)
            if wf_control_cfg is not None and wf_control_cfg.active_orchestration_enabled:
                from alphaapollo.domains.robotics.environment.workflow_control import (
                    ClosedLoopWorkflowEnvironment,
                )

                env = ClosedLoopWorkflowEnvironment(env, robot=robot)
        return env

    return _configured_environment_factory


def _build_workflow_runtimes(
    config: RoboticsRunConfig,
    *,
    spec: _WorkflowMethodSpec,
    specs: Mapping[str, Any],
    environment_factory: Callable[[Any], Any],
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
    owned: list[object],
) -> tuple[dict[str, Any], dict[str, Any]]:
    runtimes: dict[str, Any] = {}
    formats = verifier_resources._fake_verifier_formats(verifier_specs)
    runtime_identities: dict[str, Any] = {}
    toolset = spec.single_agent.toolset if spec.single_agent is not None else None
    for name, selected in sorted(spec.runtime_tools.items()):
        runtime, backend = runtime_resources._build_runtime(
            _with_conversation_header(spec.runtimes[name], toolset),
            environment_factory=environment_factory,
            verifier_formats=formats.get(name, {}),
            tools=tuple(specs[tool].to_openai_tool() for tool in selected),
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
            "max_turns": None if external else spec.runtimes[name].options["max_turns"],
        }
        if external:
            session_options = spec.runtimes[name].session_options
            assert session_options is not None
            runtime_identities[name].update(
                agent=runtime_config["agent"],
                sampling_controlled_by="external_agent",
                session_timeout_s=session_options.get("timeout_s"),
                post_termination_grace_s=spec.runtimes[name].options["post_termination_grace_s"],
            )
            if runtime_config["agent"] in ("pi", "codex_via_pi") and session_options.get(
                "sampling"
            ):
                runtime_identities[name]["sampling"] = _thaw_json(session_options["sampling"])
    return runtimes, runtime_identities


def _build_episode_session(
    *,
    profile: Any,
    spec: _WorkflowMethodSpec,
    adapter: Any,
    load_artifact: Callable[..., bytes],
    memory: Any,
    perception_provider: Any,
    locate_service_identity: Mapping[str, str] | None,
    vla_service: dict[str, Any] | None,
) -> Any:
    from alphaapollo.domains.robotics.planning.methods.agentic import (
        AgentEpisodeSession,
        WorkflowEpisodeSession,
    )

    capabilities = spec.capabilities
    perception = capabilities.perception
    single_agent = spec.single_agent
    session_type = AgentEpisodeSession if single_agent is not None else WorkflowEpisodeSession
    return session_type(
        adapter=adapter,
        load_artifact=load_artifact,
        # Stage prompts are authored only by Workflow roles. This root prompt
        # is retained only in the aggregate task/evidence projection.
        system_prompt=(
            single_agent.system_prompt if single_agent is not None else "Robotics Workflow episode"
        ),
        image_frame=(single_agent.image_frame or "upright") if single_agent else "upright",
        vla_review=single_agent.vla_review if single_agent else False,
        require_original_vla_instruction=(
            single_agent.require_original_vla_instruction if single_agent else False
        ),
        task_requirements=single_agent.task_requirements if single_agent else None,
        toolset=single_agent.toolset if single_agent else None,
        locate_service=single_agent.locate_service if single_agent else None,
        model_image_format=single_agent.model_image_format if single_agent else None,
        locate_service_identity=locate_service_identity,
        **({"vla_service": vla_service} if vla_service is not None else {}),
        action_feedback=single_agent.action_feedback if single_agent else False,
        vla_action_receipts=single_agent.vla_action_receipts if single_agent else False,
        min_vla_actions=single_agent.min_vla_actions if single_agent else None,
        idle_fallback=single_agent.idle_fallback if single_agent else None,
        vla_stall_policy=single_agent.vla_stall_policy if single_agent else None,
        public_time_budget=single_agent.public_time_budget if single_agent else False,
        prediction_horizon=profile.prediction_horizon,
        replan_steps=profile.replan_steps,
        max_vla_actions=spec.max_vla_actions,
        tool_timeout_s=spec.tool_timeout_s,
        runtime_max_turns=spec.max_turns,
        quarantine=None if adapter is None else adapter.quarantine,
        memory=memory,
        tool_ids=capabilities.tool_ids,
        perception_provider=perception_provider,
        perception_capabilities=(None if perception is None else perception.capabilities),
        perception_provider_identity=(None if perception is None else perception.identity()),
        arm_names=capabilities.arm_names,
        control_arm_limits=capabilities.control_arm_limits,
        **(
            {"workspace": single_agent.workspace}
            if single_agent is not None and single_agent.workspace is not None
            else {}
        ),
        **({"prompt_layers": spec.prompt_layers} if spec.prompt_layers is not None else {}),
    )


def _collect_workflow_tool_specs(
    session: Any,
    single_agent: _AgentMethodSpec | None,
    workspace_tool_ids: tuple[str, ...],
) -> dict[str, Any]:
    specs = {tool_spec.tool_id: tool_spec for tool_spec in session.tool_specs()}
    workspace_cfg = single_agent.workspace if single_agent is not None else None
    pi_tools = workspace_pi_tools(workspace_cfg)
    shell_tools = workspace_shell_tools(workspace_cfg)
    specs.update(
        (workspace_spec.tool_id, workspace_spec)
        for workspace_spec in (
            *(EPISODE_SPECS if pi_tools is None else pi_tools.specs),
            *(() if shell_tools is None else shell_tools.specs),
        )
        if workspace_spec.tool_id in workspace_tool_ids
    )
    return specs


def _build_workflow_verifiers(
    config: RoboticsRunConfig,
    *,
    workflow: Any,
    session: Any,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
    runtimes: Mapping[str, Any],
    owned: list[object],
) -> dict[str, object]:
    verifiers: dict[str, object] = {}
    for name, verifier_spec in verifier_specs.items():
        if verifier_spec is not None:
            effective_role = workflow.get_role(verifier_spec.role.id)
            verifier_spec = replace(
                verifier_spec, config=replace(verifier_spec.config, tools=effective_role.tools)
            )
        resource = config.verifiers[name]
        verifier, dependencies = verifier_resources._build_verifier(
            robotics_verification.agent_resource(resource), verifier_spec, runtimes
        )
        owned.extend((*dependencies, verifier))
        if resource.options.get("stop_review", False):
            from alphaapollo.domains.robotics.planning.verification import RoboticsStopVerifier

            verifier = RoboticsStopVerifier(verifier, read_state=session.stop_review_state)
        verifiers[name] = verifier
    return verifiers


def _build_robotics_workflow_method(
    config: RoboticsRunConfig,
    *,
    spec: _WorkflowMethodSpec,
    root: Path | None = None,
    workflow_replica_index: int | None = None,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
    adapter: Any,
    load_artifact: Callable[..., bytes],
    owned: list[object],
    pi_configured_default: bool = False,
    pi_runner_version: str | None = None,
) -> tuple[RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod, Mapping[str, Any]]:
    """Compose configured roles around one shared, controller-owned episode."""

    from alphaapollo.workflows.setup.robotics.memory import build_robotics_episode_memory
    from alphaapollo.workflows.setup.robotics.workflow import RoboticsWorkflowMethod

    assert config.driver is not None
    profile = config.evaluation_profile
    assert profile is not None
    workflow = spec.workflow
    capabilities = spec.capabilities
    tool_ids = capabilities.tool_ids
    perception = capabilities.perception
    perception_provider = perception.build() if perception is not None else None
    if perception_provider is not None:
        owned.append(perception_provider)
    single_agent = spec.single_agent
    memory = build_robotics_episode_memory(config, root=root)
    if memory is not None:
        owned.append(memory)
    locate_service_identity, vla_service, vla_service_identity = _probe_external_services(
        config, single_agent, tool_ids
    )
    session = _build_episode_session(
        profile=profile,
        spec=spec,
        adapter=adapter,
        load_artifact=load_artifact,
        memory=memory,
        perception_provider=perception_provider,
        locate_service_identity=locate_service_identity,
        vla_service=vla_service,
    )
    specs = _collect_workflow_tool_specs(session, single_agent, capabilities.workspace_tool_ids)
    environment_factory = _wrap_environment_factory(
        session, single_agent, adapter=adapter, tool_ids=tool_ids
    )
    runtimes, runtime_identities = _build_workflow_runtimes(
        config,
        spec=spec,
        specs=specs,
        environment_factory=environment_factory,
        verifier_specs=verifier_specs,
        owned=owned,
    )
    workflow_method = RoboticsWorkflowMethod(
        workflow,
        session,
        runtimes,
        branch_index=workflow_replica_index,
        single_agent=single_agent is not None,
        physical_form_routing=(
            single_agent.physical_form_routing if single_agent is not None else None
        ),
    )
    workflow_method.bind_verifiers(
        _build_workflow_verifiers(
            config,
            workflow=workflow,
            session=session,
            verifier_specs=verifier_specs,
            runtimes=workflow_method.runtimes,
            owned=owned,
        )
    )
    method_identity = _workflow_method_identity(
        config,
        spec=spec,
        runtime_identities=runtime_identities,
        workflow_replica_index=workflow_replica_index,
        pi_configured_default=pi_configured_default,
        pi_runner_version=pi_runner_version,
        locate_service_identity=locate_service_identity,
        vla_service_identity=vla_service_identity,
    )
    return workflow_method, method_identity
