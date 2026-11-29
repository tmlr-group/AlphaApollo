"""Integration tests for Track C workflow control, physical-form routing, and OFF invariance."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from alphacore.generation.vla.result import VLAResult

from alphaapollo.domains.robotics.environment.environment import RobotEnvironment
from alphaapollo.domains.robotics.environment.physical_form_routing import (
    ROUTE_PROGRAMMATIC_GEOMETRY,
    ROUTE_VLA,
    PhysicalFormRoutingConfig,
    parse_physical_form_routing_config,
)
from alphaapollo.domains.robotics.environment.workflow_control import WorkflowControlConfig
from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction
from alphaapollo.domains.robotics.planning.methods.agentic import AgentEpisodeSession
from alphaapollo.domains.robotics.runtime import (
    EpisodeResetContext,
    RobotAction,
    RobotObservation,
    RobotTask,
    RobotTransition,
)
from alphaapollo.domains.robotics.tools import RoboticsToolExecutor
from alphaapollo.domains.robotics.tools import default_toolset as dt
from alphaapollo.reasoning.agents import AlphaApolloAgentRuntime
from alphaapollo.tool_execution.environments import EnvironmentContext
from alphaapollo.tool_execution.environments.default import ExecutorToolBridge
from alphaapollo.tool_execution.tools import ToolCatalog
from alphaapollo.workflows.config import ConfigError, RoleConfig, StepConfig, WorkflowConfig
from alphaapollo.workflows.plans import WorkflowPlan as Workflow
from alphaapollo.workflows.setup.robotics import methods
from alphaapollo.workflows.setup.robotics._methods import workspace as method_workspace
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.resources import validate_composition_config
from alphaapollo.workflows.setup.robotics.workflow import RoboticsWorkflowMethod
from tests.integration.examples.robotics.test_robodojo_default_toolset_recipes import (
    V1_GRANT,
    _changed,
    _compose_v1,
    _validate,
)
from tests.integration.examples.robotics.test_robodojo_default_toolset_recipes import (
    integrated as integrated,
)
from tests.integration.workflows.test_robodojo_evaluation import prepared as prepared
from tests.unit.common.execution.tools.test_default_toolset import _png, _scripted
from tests.unit.reasoning.robotics.methods.test_workflow_session import (
    _Backend,
    _call,
    _Generation,
)

_DETAIL_DESCRIPTIONS_PATH = (
    Path(__file__).resolve().parents[3]
    / "alphaapollo/domains/robotics/robodojo_detail_descriptions.json"
)
_OFFICIAL_DESCRIPTIONS: dict[str, str] = json.loads(
    _DETAIL_DESCRIPTIONS_PATH.read_text(encoding="utf-8")
)

_P1_RECIPE = "robodojo_default_toolset_gpt.yaml"
_WORKFLOW_RECIPE = "robodojo_default_toolset_workflow_hints_gpt.yaml"
_RUNS_DIR = Path(__file__).resolve().parents[3] / "examples/robotics/configs/runs"


def _skip_unless_shipped(recipe: str) -> None:
    """The workflow-hints recipes are internal and absent from RoboDojo release cuts."""

    if not (_RUNS_DIR / recipe).is_file():
        pytest.skip(f"{recipe} is not part of every distribution")


def _make_toolset_env(
    tmp_path: Path,
    *,
    configure_disabled_explicitly: bool = False,
    instruction: str | None = None,
    task_id: str = "build_tower",
    include_vla_tool: bool = False,
) -> tuple[RobotEnvironment, Any, Any]:
    rpc, episode = _scripted(tmp_path)
    toolset = dt.DefaultToolset(episode)
    executors = {tool_id: toolset for tool_id in dt.EXECUTABLE_TOOL_IDS}
    png = _png()
    specs = (
        (*dt.TOOL_SPECS, dt.VLA_ACT_GATED_SPEC, dt.FINISH_SPEC)
        if include_vla_tool
        else (*dt.TOOL_SPECS, dt.FINISH_SPEC)
    )
    resolved_instruction = instruction or _OFFICIAL_DESCRIPTIONS["build_tower"]
    env = RobotEnvironment(
        episode=episode,
        instruction=dt.task_message(resolved_instruction),
        task_id=task_id,
        benchmark="robodojo",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
        ),
        catalog=ToolCatalog(specs),
        max_episode_steps=60,
        deadline_monotonic=None,
        tool_timeout_s=30,
        load_artifact=lambda _ref: png,
        toolset=toolset,
        toolset_finish_spec=dt.FINISH_SPEC,
    )
    if configure_disabled_explicitly:
        env.configure_workflow_control(None)
        env.configure_physical_form_routing(None, vla_available=False)
    return env, rpc, episode


# ---------------------------------------------------------------------------
# 1. MANDATORY INVARIANT TEST: Workflow OFF == P1 / origin/main byte-for-byte
# ---------------------------------------------------------------------------


def test_workflow_off_matches_p1_baseline_byte_for_byte(
    prepared, monkeypatch, tmp_path, integrated
) -> None:
    raw_omitted = _compose_v1(monkeypatch, tmp_path, _P1_RECIPE)
    raw_disabled = deepcopy(raw_omitted)
    raw_disabled["driver"]["options"]["workflow_control"] = {"enabled": False}
    raw_disabled["driver"]["options"]["physical_form_routing"] = {"enabled": False}

    cfg_omitted = parse_robotics_run_config(raw_omitted)
    cfg_disabled = parse_robotics_run_config(raw_disabled)
    validate_composition_config(cfg_omitted)
    validate_composition_config(cfg_disabled)

    spec_omitted = _validate(raw_omitted)
    spec_disabled = _validate(raw_disabled)

    # 1a. Effective system prompt is byte-for-byte identical to canonical P1 default_toolset prompt.
    expected_prompt = dt.system_prompt(dt.TOOLSET_PROGRAMS_ID, general_tools=True)
    expected_digest = hashlib.sha256(expected_prompt.encode("utf-8")).hexdigest()
    assert spec_omitted.system_prompt == expected_prompt
    assert spec_disabled.system_prompt == expected_prompt
    assert hashlib.sha256(spec_omitted.system_prompt.encode("utf-8")).hexdigest() == expected_digest
    assert spec_omitted.system_prompt.encode("utf-8") == spec_disabled.system_prompt.encode("utf-8")
    assert spec_omitted.capabilities.runtime_tool_ids == tuple(V1_GRANT)
    assert spec_disabled.capabilities.runtime_tool_ids == tuple(V1_GRANT)
    assert spec_omitted.workflow_control is None
    assert spec_disabled.workflow_control is None
    assert spec_omitted.physical_form_routing is None
    assert spec_disabled.physical_form_routing is None

    # 1b. Method identity omits workflow_control & physical_form_routing and equals baseline.
    monkeypatch.setattr(
        method_workspace, "workspace_interface_sha256", lambda *args, **kwargs: kwargs
    )
    id_omitted = methods._agent_method_identity(
        cfg_omitted, spec=spec_omitted, pi_configured_default=False, pi_runner_version=None
    )
    id_disabled = methods._agent_method_identity(
        cfg_disabled, spec=spec_disabled, pi_configured_default=False, pi_runner_version=None
    )
    assert "workflow_control" not in id_omitted
    assert "physical_form_routing" not in id_omitted
    assert "workflow_control" not in id_disabled
    assert "physical_form_routing" not in id_disabled
    assert id_omitted == id_disabled

    # 1c. Every tool spec `to_openai_tool()` JSON and RobotEnvironment init/step observations
    #     & execution_evidence keys are byte-for-byte identical when workflow is off.
    dir_a = tmp_path / "env_omitted"
    dir_b = tmp_path / "env_disabled"
    dir_a.mkdir()
    dir_b.mkdir()
    env_a, _, ep_a = _make_toolset_env(dir_a, configure_disabled_explicitly=False)
    env_b, _, ep_b = _make_toolset_env(dir_b, configure_disabled_explicitly=True)
    try:
        expected_specs = [
            json.dumps(s.to_openai_tool(), sort_keys=True) for s in (*dt.TOOL_SPECS, dt.FINISH_SPEC)
        ]
        specs_a = [json.dumps(s.to_openai_tool(), sort_keys=True) for s in env_a.tool_specs()]
        specs_b = [json.dumps(s.to_openai_tool(), sort_keys=True) for s in env_b.tool_specs()]
        assert specs_a == expected_specs
        assert specs_b == expected_specs

        ctx = EnvironmentContext(
            session_id="invariant",
            actor="solver",
            task_id="build_tower",
            user_prompt=dt.task_message(_OFFICIAL_DESCRIPTIONS["build_tower"]),
            task_payload={},
        )
        init_a = env_a.init(ctx)
        init_b = env_b.init(ctx)
        assert init_a.observation == init_b.observation
        assert "physical_form_routing" not in init_a.metadata
        assert "physical_form_routing" not in init_b.metadata

        # Execute identical missed grasp + lateral move -> zero workflow keys and identical bytes.
        grasp_call = {
            "id": "call-1",
            "type": "function",
            "function": {"name": "grasp", "arguments": json.dumps({"arms": ["right"]})},
        }
        tr_a1 = env_a.step(grasp_call)
        tr_b1 = env_b.step(grasp_call)
        assert tr_a1.observation == tr_b1.observation

        pose = list(json.loads(tr_a1.observation)["arms"]["right"]["pose"])
        pose[0] += 0.15
        move_call = {
            "id": "call-2",
            "type": "function",
            "function": {
                "name": "move",
                "arguments": json.dumps({"targets": [{"arm": "right", "pose": pose}]}),
            },
        }
        tr_a2 = env_a.step(move_call)
        tr_b2 = env_b.step(move_call)
        assert tr_a2.observation == tr_b2.observation

        for obs_text in (
            tr_a1.observation,
            tr_a2.observation,
            tr_b1.observation,
            tr_b2.observation,
        ):
            parsed = json.loads(obs_text)
            assert "workflow_pause" not in parsed
            assert "workflow_push" not in parsed
            assert "physical_form_route" not in parsed

        ev_a = env_a.execution_evidence
        ev_b = env_b.execution_evidence
        assert set(ev_a) == set(ev_b)
        for forbidden in ("workflow_control", "physical_form_routing"):
            assert forbidden not in ev_a
            assert forbidden not in ev_b
        for turn in (*ev_a["turns"], *ev_b["turns"]):
            assert "workflow_pause" not in turn
            assert "workflow_push" not in turn
    finally:
        env_a.close()
        env_b.close()
        ep_a.close()
        ep_b.close()


# ---------------------------------------------------------------------------
# 2. Recipe validation: robodojo_default_toolset_workflow_hints_gpt.yaml
# ---------------------------------------------------------------------------


def test_workflow_gpt_recipe_composes_and_preserves_p1_prompt_and_toolset(
    prepared, monkeypatch, tmp_path, integrated
) -> None:
    _skip_unless_shipped(_WORKFLOW_RECIPE)
    base_raw = _compose_v1(monkeypatch, tmp_path, _P1_RECIPE)
    wf_raw = _compose_v1(monkeypatch, tmp_path, _WORKFLOW_RECIPE)

    assert _changed(base_raw, wf_raw) == {
        "execution.run_id",
        "driver.options.workflow_control",
        "driver.options.physical_form_routing",
    }

    wf_config = parse_robotics_run_config(wf_raw)
    validate_composition_config(wf_config)
    wf_spec = _validate(wf_raw)
    base_spec = _validate(base_raw)

    assert wf_spec.workflow_control == WorkflowControlConfig()
    assert wf_spec.physical_form_routing == PhysicalFormRoutingConfig(
        mode="advisory", publish_in_observation=False, allow_vla_fallback=True
    )
    # P1 system prompt and toolset remain byte-for-byte identical.
    assert wf_spec.toolset == base_spec.toolset == dt.TOOLSET_PROGRAMS_ID
    assert wf_spec.capabilities.runtime_tool_ids == tuple(V1_GRANT)
    assert wf_spec.system_prompt == base_spec.system_prompt

    monkeypatch.setattr(
        method_workspace, "workspace_interface_sha256", lambda *args, **kwargs: kwargs
    )
    base_id = methods._agent_method_identity(
        parse_robotics_run_config(base_raw),
        spec=base_spec,
        pi_configured_default=False,
        pi_runner_version=None,
    )
    wf_id = methods._agent_method_identity(
        wf_config, spec=wf_spec, pi_configured_default=False, pi_runner_version=None
    )
    assert wf_id["workflow_control"] == WorkflowControlConfig().identity()
    assert wf_id["physical_form_routing"] == wf_spec.physical_form_routing.identity()
    assert wf_id["toolset"] == base_id["toolset"]
    assert wf_id["system_prompt_digest"] == base_id["system_prompt_digest"]


# ---------------------------------------------------------------------------
# 3. Config rejection tests
# ---------------------------------------------------------------------------


def test_workflow_control_and_routing_config_rejections(
    prepared, monkeypatch, tmp_path, integrated
) -> None:
    base_raw = _compose_v1(monkeypatch, tmp_path, _P1_RECIPE)

    # allow_vla_fallback=false in vla_direct mode without deployment/policy -> ConfigError.
    no_vla_direct = deepcopy(base_raw)
    no_vla_direct["driver"]["options"]["physical_form_routing"] = {
        "enabled": True,
        "mode": "vla_direct",
        "allow_vla_fallback": False,
    }
    with pytest.raises(ConfigError, match="requires a configured VLA deployment or policy"):
        _validate(no_vla_direct)

    # allow_vla_fallback=false in vla_tool_hint mode without vla_act grant -> ConfigError.
    no_vla_hint = deepcopy(base_raw)
    no_vla_hint["driver"]["options"]["physical_form_routing"] = {
        "enabled": True,
        "mode": "vla_tool_hint",
        "allow_vla_fallback": False,
    }
    with pytest.raises(ConfigError, match="requires vla_act"):
        _validate(no_vla_hint)

    # Unknown keys in workflow_control -> ConfigError.
    bad_wf_key = deepcopy(base_raw)
    bad_wf_key["driver"]["options"]["workflow_control"] = {
        "enabled": True,
        "nonexistent_flag": True,
    }
    with pytest.raises(ConfigError, match="unsupported option"):
        _validate(bad_wf_key)

    # Unknown keys in physical_form_routing -> ConfigError.
    bad_pf_key = deepcopy(base_raw)
    bad_pf_key["driver"]["options"]["physical_form_routing"] = {
        "enabled": True,
        "mode": "advisory",
        "bogus_key": 123,
    }
    with pytest.raises(ConfigError, match="unsupported option"):
        _validate(bad_pf_key)


# ---------------------------------------------------------------------------
# 4. RoboticsWorkflowMethod physical_form_routing vla_direct bypass tests
# ---------------------------------------------------------------------------


class _FakeVLAAdapter:
    """Minimal PublicVLAAdapter returning a deterministic chunk matching prediction_horizon."""

    def __init__(self, *, horizon: int = 2) -> None:
        self._horizon = horizon
        self.calls: list[tuple[Any, str]] = []

    def infer(self, *, observation: Any, prompt: str) -> VLAResult:
        self.calls.append((observation, prompt))
        return VLAResult(
            actions=(RobotAction(kind="continuous", arguments={"values": [0.0] * 7}),)
            * self._horizon,
            provider="fake-vla",
            model="fake-pi0",
        )

    def quarantine(self, _error: BaseException) -> None:
        return None


def _make_interaction(*, instruction: str, success_after: int = 2, horizon: int = 6):
    backend = _Backend(
        initial_observation=RobotObservation(state={"step": 0}),
        transitions=tuple(
            RobotTransition(
                observation=RobotObservation(state={"step": idx}),
                steps_used=idx,
                terminated=idx == success_after,
                truncated=False,
                success=True if idx == success_after else None,
                termination_reason="task_success" if idx == success_after else None,
            )
            for idx in range(1, (success_after or horizon) + 1)
        ),
    )
    task = RobotTask(
        task_id="test-task",
        benchmark="libero",
        instruction=instruction,
        environment_version="test-v1",
    )
    ctx = EpisodeResetContext(episode_id="ep-1", initial_state_index=0, simulator_seed=0)
    reset = backend.reset(task, ctx)
    return EpisodeInteraction(
        backend=backend,
        task=task,
        reset_context=ctx,
        reset=reset,
        observation=reset.observation,
        policy_horizon=horizon,
    )


def _make_single_agent_method(
    *,
    adapter: _FakeVLAAdapter | None,
    routing: PhysicalFormRoutingConfig,
):
    tool_ids = ("vla_act", "finish") if adapter is not None else ("review_history", "finish")
    session = AgentEpisodeSession(
        adapter=adapter,
        load_artifact=lambda _ref: b"",
        system_prompt="Solve the robotics task.",
        prediction_horizon=2,
        replan_steps=2,
        max_vla_actions=2,
        tool_timeout_s=None,
        runtime_max_turns=4,
        quarantine=None if adapter is None else adapter.quarantine,
        tool_ids=tool_ids,
        memory=None,
        arm_names=(),
    )
    captured_envs: list[RobotEnvironment] = []

    def env_factory(task: Any) -> Any:
        env = session.environment_factory(task)
        robot = methods._unwrap_robot_environment(env)
        if robot is not None:
            robot.configure_physical_form_routing(routing, vla_available=adapter is not None)
            captured_envs.append(robot)
        return env

    gen = _Generation([_call("finish", status="success", summary="done")])
    runtime = AlphaApolloAgentRuntime(
        gen,
        environment_factory=env_factory,
        model="fake-model",
        tools=tuple(spec.to_openai_tool() for spec in session.tool_specs()),
        max_turns=4,
    )
    workflow = Workflow.from_config(
        WorkflowConfig(
            version=1,
            name="robotics_agent",
            roles=(
                RoleConfig(
                    id="agent",
                    target="agent_rt",
                    system_prompt="Solve the robotics task.",
                    tools=tool_ids,
                    input_template="{problem}",
                ),
            ),
            steps=(StepConfig(id="agent", kind="agent", role="agent", output=True),),
            entry_step="agent",
        )
    )
    method = RoboticsWorkflowMethod(
        workflow,
        session,
        {"agent_rt": runtime},
        single_agent=True,
        physical_form_routing=routing,
    )
    method.bind_verifiers({})
    return method, gen, captured_envs


def test_vla_direct_bypasses_agent_runtime_on_deformable_task() -> None:
    adapter = _FakeVLAAdapter(horizon=2)
    routing = PhysicalFormRoutingConfig(mode="vla_direct", allow_vla_fallback=True)
    method, gen, captured_envs = _make_single_agent_method(adapter=adapter, routing=routing)

    interaction = _make_interaction(
        instruction=_OFFICIAL_DESCRIPTIONS["fold_clothes"], success_after=2
    )
    outcome = method.run_episode(interaction)

    # Agent runtime was completely bypassed (0 LLM calls, 0 environments built).
    assert len(gen.requests) == 0
    assert captured_envs == []
    assert len(adapter.calls) == 1
    assert interaction.policy_steps == 2
    assert interaction.terminal is True

    pf_evidence = outcome.evidence["physical_form_routing"]
    assert pf_evidence["classified_route"] == ROUTE_VLA
    assert pf_evidence["effective_route"] == ROUTE_VLA
    assert pf_evidence["dispatch"] == "direct_vla_bypass"
    assert pf_evidence["regime"] == "deformable_manipulation"
    assert pf_evidence["fallback_reason"] is None
    assert outcome.evidence["vla_direct"] == {"inferences": 1, "policy_steps": 2}
    assert outcome.usage == {"vla_inference_calls": 1}


def test_vla_direct_runs_agent_runtime_on_rigid_task() -> None:
    adapter = _FakeVLAAdapter(horizon=2)
    routing = PhysicalFormRoutingConfig(mode="vla_direct", allow_vla_fallback=True)
    method, gen, captured_envs = _make_single_agent_method(adapter=adapter, routing=routing)

    interaction = _make_interaction(
        instruction=_OFFICIAL_DESCRIPTIONS["build_tower"], success_after=2
    )
    method.run_episode(interaction)

    # Normal agent runtime ran; VLA direct bypass was NOT taken.
    assert len(gen.requests) == 1
    assert len(adapter.calls) == 0
    assert len(captured_envs) == 1
    pf_evidence = captured_envs[0].execution_evidence["physical_form_routing"]
    assert pf_evidence["classified_route"] == ROUTE_PROGRAMMATIC_GEOMETRY
    assert pf_evidence["effective_route"] == ROUTE_PROGRAMMATIC_GEOMETRY
    assert pf_evidence["dispatch"] == "agent_default"
    assert pf_evidence["fallback_reason"] is None


def test_vla_direct_gracefully_falls_back_when_vla_unavailable() -> None:
    routing = PhysicalFormRoutingConfig(mode="vla_direct", allow_vla_fallback=True)
    method, gen, captured_envs = _make_single_agent_method(adapter=None, routing=routing)

    interaction = _make_interaction(
        instruction=_OFFICIAL_DESCRIPTIONS["fold_clothes"], success_after=2
    )
    method.run_episode(interaction)

    # Gracefully fell back to normal agent runtime without crashing.
    assert len(gen.requests) == 1
    assert len(captured_envs) == 1
    pf_evidence = captured_envs[0].execution_evidence["physical_form_routing"]
    assert pf_evidence["classified_route"] == ROUTE_VLA
    assert pf_evidence["effective_route"] == ROUTE_PROGRAMMATIC_GEOMETRY
    assert pf_evidence["dispatch"] == "agent_default"
    assert pf_evidence["vla_available"] is False
    assert pf_evidence["fallback_reason"] == "vla_unavailable"


def test_physical_form_routing_vla_tool_hint_publishes_route_in_init_observation(
    tmp_path: Path,
) -> None:
    routing = parse_physical_form_routing_config({"enabled": True, "mode": "vla_tool_hint"})
    assert routing == PhysicalFormRoutingConfig(
        mode="vla_tool_hint", publish_in_observation=True, allow_vla_fallback=True
    )

    dir_cloth = tmp_path / "cloth"
    dir_rigid = tmp_path / "rigid"
    dir_cloth.mkdir()
    dir_rigid.mkdir()
    env_cloth, _, ep_cloth = _make_toolset_env(
        dir_cloth,
        instruction=_OFFICIAL_DESCRIPTIONS["fold_clothes"],
        task_id="fold_clothes",
        include_vla_tool=True,
    )
    env_rigid, _, ep_rigid = _make_toolset_env(
        dir_rigid,
        instruction=_OFFICIAL_DESCRIPTIONS["build_tower"],
        task_id="build_tower",
        include_vla_tool=True,
    )
    try:
        env_cloth.configure_physical_form_routing(routing, vla_available=False)
        init_cloth = env_cloth.init(
            EnvironmentContext(
                session_id="hint-cloth",
                actor="solver",
                task_id="fold_clothes",
                user_prompt=dt.task_message(_OFFICIAL_DESCRIPTIONS["fold_clothes"]),
                task_payload={},
            )
        )
        cloth_obs = json.loads(init_cloth.observation[1]["text"])
        assert cloth_obs["physical_form_route"] == {
            "route": ROUTE_VLA,
            "regime": "deformable_manipulation",
            "vla_available": True,
            "recommended_mode": "vla_act",
        }
        cloth_ev = env_cloth.execution_evidence["physical_form_routing"]
        assert cloth_ev["mode"] == "vla_tool_hint"
        assert cloth_ev["dispatch"] == "agent_vla_tool_hint"
        assert cloth_ev["fallback_reason"] is None

        env_rigid.configure_physical_form_routing(routing, vla_available=True)
        init_rigid = env_rigid.init(
            EnvironmentContext(
                session_id="hint-rigid",
                actor="solver",
                task_id="build_tower",
                user_prompt=dt.task_message(_OFFICIAL_DESCRIPTIONS["build_tower"]),
                task_payload={},
            )
        )
        rigid_obs = json.loads(init_rigid.observation[1]["text"])
        assert rigid_obs["physical_form_route"] == {
            "route": ROUTE_PROGRAMMATIC_GEOMETRY,
            "regime": "rigid_body_geometry",
            "vla_available": True,
            "recommended_mode": ROUTE_PROGRAMMATIC_GEOMETRY,
        }
        rigid_ev = env_rigid.execution_evidence["physical_form_routing"]
        assert rigid_ev["mode"] == "vla_tool_hint"
        assert rigid_ev["dispatch"] == "agent_default"
        assert rigid_ev["fallback_reason"] is None
    finally:
        env_cloth.close()
        env_rigid.close()
        ep_cloth.close()
        ep_rigid.close()


def test_vla_direct_with_adapter_none_and_vla_act_tool_records_vla_unavailable(
    tmp_path: Path,
) -> None:
    routing = PhysicalFormRoutingConfig(mode="vla_direct", allow_vla_fallback=True)
    env, _, episode = _make_toolset_env(
        tmp_path,
        instruction=_OFFICIAL_DESCRIPTIONS["fold_clothes"],
        task_id="fold_clothes",
        include_vla_tool=True,
    )
    try:
        assert "vla_act" in {spec.tool_id for spec in env.tool_specs()}
        # With adapter=None, direct VLA bypass is unavailable even if vla_act is in tool_specs.
        env.configure_physical_form_routing(routing, vla_available=False)
        init_direct = env.init(
            EnvironmentContext(
                session_id="direct-no-adapter",
                actor="solver",
                task_id="fold_clothes",
                user_prompt=dt.task_message(_OFFICIAL_DESCRIPTIONS["fold_clothes"]),
                task_payload={},
            )
        )
        assert "physical_form_route" not in json.loads(init_direct.observation[1]["text"])
        pf_evidence = env.execution_evidence["physical_form_routing"]
        assert pf_evidence["mode"] == "vla_direct"
        assert pf_evidence["classified_route"] == ROUTE_VLA
        assert pf_evidence["effective_route"] == ROUTE_PROGRAMMATIC_GEOMETRY
        assert pf_evidence["dispatch"] == "agent_default"
        assert pf_evidence["vla_available"] is False
        assert pf_evidence["fallback_reason"] == "vla_unavailable"
    finally:
        env.close()
        episode.close()


@pytest.mark.parametrize(
    ("recipe_name", "base_recipe", "expected_toolset", "has_vla", "expected_protocol"),
    [
        (
            "robodojo_default_toolset_programs_single_view_workflow_hints_gpt.yaml",
            "robodojo_default_toolset_programs_single_view_gpt.yaml",
            dt.TOOLSET_PROGRAMS_SINGLE_VIEW_ID,
            False,
            "workflow_control_hints",
        ),
        (
            "robodojo_default_toolset_programs_single_view_vla_workflow_hints_gpt.yaml",
            "robodojo_default_toolset_programs_single_view_vla_gpt.yaml",
            dt.TOOLSET_PROGRAMS_SINGLE_VIEW_VLA_ID,
            True,
            "workflow_control_hints",
        ),
        (
            "robodojo_default_toolset_programs_single_view_vla_workflow_gpt.yaml",
            "robodojo_default_toolset_programs_single_view_vla_gpt.yaml",
            dt.TOOLSET_PROGRAMS_SINGLE_VIEW_VLA_ID,
            True,
            "workflow_control_closed_loop",
        ),
    ],
)
def test_composed_workflow_recipes_compose_and_preserve_base_toolset_and_prompt(
    prepared,
    monkeypatch,
    tmp_path,
    integrated,
    recipe_name: str,
    base_recipe: str,
    expected_toolset: str,
    has_vla: bool,
    expected_protocol: str,
) -> None:
    _skip_unless_shipped(recipe_name)
    if has_vla:
        monkeypatch.setenv("APOLLO_ROBODOJO_CHECKPOINT_SHA256", "d" * 64)
    base_raw = _compose_v1(monkeypatch, tmp_path, base_recipe)
    wf_raw = _compose_v1(monkeypatch, tmp_path, recipe_name)

    assert _changed(base_raw, wf_raw) == {
        "execution.run_id",
        "driver.options.workflow_control",
        "driver.options.physical_form_routing",
    }

    wf_config = parse_robotics_run_config(wf_raw)
    validate_composition_config(wf_config)
    base_spec = _validate(base_raw)
    wf_spec = _validate(wf_raw)

    assert wf_spec.toolset == base_spec.toolset == expected_toolset
    assert wf_spec.system_prompt == base_spec.system_prompt
    assert wf_spec.capabilities.runtime_tool_ids == base_spec.capabilities.runtime_tool_ids
    wf_identity = wf_spec.workflow_control.identity()
    assert wf_identity["protocol"] == expected_protocol
    assert len(wf_identity["implementation_sha256"]) == 16
    if expected_protocol == "workflow_control_closed_loop":
        assert wf_spec.workflow_control.active_orchestration_enabled is True
        assert wf_spec.workflow_control.vla_escalation is True
        assert wf_spec.workflow_control.active_stall_recovery is False
        assert wf_spec.workflow_control.empty_carry_guard is False
        assert wf_spec.workflow_control.motion_fault_guard is False
        assert wf_spec.workflow_control.defer_guard is False
        assert wf_spec.workflow_control.empty_transit_guard is False
    else:
        assert wf_spec.workflow_control == WorkflowControlConfig()
        assert wf_spec.workflow_control.active_orchestration_enabled is False
    assert wf_spec.physical_form_routing == PhysicalFormRoutingConfig(
        mode="advisory", publish_in_observation=False, allow_vla_fallback=True
    )


def test_composed_skills_workflow_recipe_validates_and_leaves_p1_defaults_untouched(
    prepared,
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(method_workspace, "PiFileTools", lambda node, package: None)
    monkeypatch.setenv("APOLLO_ROBODOJO_CHECKPOINT_SHA256", "d" * 64)

    base_raw = _compose_v1(
        monkeypatch,
        tmp_path,
        "robodojo_default_toolset_programs_single_view_vla_workflow_gpt.yaml",
    )
    composed_raw = _compose_v1(
        monkeypatch,
        tmp_path,
        "robodojo_default_toolset_programs_single_view_vla_skills_workflow_gpt.yaml",
    )

    assert _changed(base_raw, composed_raw) == {
        "execution.run_id",
        "driver.options.workspace.skills",
    }

    composed_cfg = parse_robotics_run_config(composed_raw)
    validate_composition_config(composed_cfg)
    base_spec = _validate(base_raw)
    composed_spec = _validate(composed_raw)

    assert composed_spec.toolset == base_spec.toolset == dt.TOOLSET_PROGRAMS_SINGLE_VIEW_VLA_ID
    assert composed_spec.capabilities.runtime_tool_ids == base_spec.capabilities.runtime_tool_ids
    assert composed_spec.workspace["skills"] == {"mode": "inline", "names": ["rigid_skills"]}
    assert "skills" not in base_spec.workspace
    assert dt.is_system_prompt(composed_spec.toolset, composed_spec.system_prompt)
    assert "### rigid_skills" in composed_spec.system_prompt
    assert composed_spec.workflow_control == base_spec.workflow_control
    assert composed_spec.workflow_control.identity()["protocol"] == "workflow_control_closed_loop"
    assert composed_spec.physical_form_routing == base_spec.physical_form_routing

    for p1_default in ("robodojo_default_toolset.yaml", "robodojo_default_toolset_gpt.yaml"):
        p1_raw = _compose_v1(monkeypatch, tmp_path, p1_default)
        p1_spec = _validate(p1_raw)
        assert p1_spec.workflow_control is None
        assert p1_spec.physical_form_routing is None
        assert "skills" not in p1_spec.workspace
