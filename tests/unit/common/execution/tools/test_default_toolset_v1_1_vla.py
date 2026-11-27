"""robodojo_default_v1_1_vla: v1.1 plus vla_act, the deployed RoboDojo VLA as one tool."""

import json
from types import SimpleNamespace

import pytest

from alphaapollo.domains.robotics.runtime import EpisodeResetContext
from alphaapollo.domains.robotics.runtime.backends.robodojo import RoboDojoBackend
from alphaapollo.domains.robotics.tools import default_toolset as dt
from alphaapollo.tool_execution.tools import ExecutionContext, ToolRequest
from alphaapollo.tool_execution.workspace import ArtifactStore
from tests.unit.common.execution.robotics.test_robodojo_backend import task
from tests.unit.common.execution.tools.test_default_toolset import (
    FORBIDDEN,
    SKILLS,
    GripperRPC,
    call,
    walk,
)
from tests.unit.common.execution.tools.test_default_toolset import rig as rig

VLA = dt.TOOLSET_V1_1_VLA_ID
VLA_LINES = (
    "vla_act lets a learned policy attempt the task or one step of it; it reports no\n"
    "result, so check the images and measure again before you continue by hand."
)
PICK_END = "Choose the motion the task asks for."


def test_vla_toolset_is_v1_1_plus_one_tool():
    assert VLA in dt.VLA_TOOLSET_IDS
    assert VLA in dt.V1_1_PROMPT_TOOLSET_IDS
    assert VLA in dt.TOOLSET_IDS and VLA in dt.V1_FAMILY_TOOLSET_IDS
    # Not a v1.1 variant in the sense of the v1.1 tables: those stay as they were.
    assert VLA not in dt.V1_1_TOOLSET_IDS and VLA not in dt.SINGLE_VIEW_TOOLSET_IDS
    assert dt.TOOL_IDS_BY_TOOLSET[VLA] == (*dt.TOOL_IDS[:-1], "vla_act", "finish")
    assert dt.REQUIRED_TOOL_IDS_BY_TOOLSET[VLA] == ("vla_act",)
    specs = dt.SPECS_BY_TOOLSET[VLA]
    assert {k: v for k, v in specs.items() if k != "vla_act"} == dt.SPECS_BY_TOOLSET[
        dt.TOOLSET_V1_1_ID
    ]
    assert specs["vla_act"] is dt.VLA_ACT_SPEC
    assert dt.VLA_ACT_SPEC.parameters["properties"] == {
        "instruction": {"type": "string"},
        "max_actions": {"type": "integer"},
    }
    assert "required" not in dt.VLA_ACT_SPEC.parameters
    bounds = f"1 to {dt.VLA_MAX_ACTIONS} control steps (default {dt.VLA_DEFAULT_ACTIONS})"
    assert bounds in dt.VLA_ACT_DESCRIPTION
    assert "{" not in dt.VLA_ACT_DESCRIPTION.replace('{"', "")
    assert (dt.VLA_DEFAULT_ACTIONS, dt.VLA_MAX_ACTIONS) == (50, 100)


def test_vla_act_belongs_only_to_the_vla_toolset():
    grant = [*dt.TOOL_IDS, "vla_act"]
    for toolset in (*dt.V0_TOOLSET_IDS, *dt.V1_TOOLSET_IDS, *dt.V1_1_TOOLSET_IDS):
        with pytest.raises(ValueError, match="vla_act"):
            dt.validate_tool_ids(grant, toolset)
    assert "vla_act" in dt.validate_tool_ids(grant, VLA)
    with pytest.raises(ValueError, match="needs the tools \\['vla_act'\\]"):
        dt.validate_tool_ids(dt.TOOL_IDS, VLA)


@pytest.mark.parametrize("general_tools, skills", [(True, None), (False, None), (True, SKILLS)])
def test_vla_prompt_is_v1_1s_plus_two_lines(general_tools, skills):
    v1_1 = dt.build_system_prompt_v1_1(skills, general_tools=general_tools)
    prompt = dt.system_prompt(VLA, general_tools=general_tools, skills=skills)
    assert prompt == v1_1.replace(PICK_END, f"{PICK_END}\n{VLA_LINES}")
    assert prompt.count(VLA_LINES) == 1
    assert prompt.index(VLA_LINES) < prompt.index("## Recover")
    assert dt.is_system_prompt(VLA, prompt)
    assert not dt.is_system_prompt(VLA, v1_1)
    for toolset in dt.V1_1_TOOLSET_IDS:
        assert not dt.is_system_prompt(toolset, prompt)
    # Programs still import only the six robot operations.
    if general_tools:
        assert "from robot import observe, locate, move, grasp, release, wait`" in prompt


def test_vla_identity_is_new_and_others_are_unchanged():
    identity = dt.toolset_identity(VLA)
    assert identity == {
        "toolset": VLA,
        "version": "v1.1",
        "sha256": "33276c7f0718330f42b46942b3a7760b6559549b122cb0b8543b44c02f71098b",
        "general_tools": ["read", "bash", "edit", "write"],
        "skills": [],
    }
    assert dt.toolset_identity(VLA, general_tools=False)["sha256"] == (
        "50b7d2fa700edfa08061e09207f0c0a7281535023e4420f2e1134d3473a8013b"
    )
    others = {
        dt.toolset_identity(toolset, general_tools=general_tools)["sha256"]
        for toolset in (*dt.V0_TOOLSET_IDS, *dt.V1_TOOLSET_IDS, *dt.V1_1_TOOLSET_IDS)
        for general_tools in (True, False)
    }
    assert identity["sha256"] not in others
    # The pinned v1.1 identity (test_default_toolset_v1_1.py) is the same object here.
    assert dt.toolset_identity(dt.TOOLSET_V1_1_ID)["sha256"] == (
        "f22d7b62a79e9fed5f0052d5c578ae360bf7a24c9cfa01cc6eab043c6f80396e"
    )


class FakePolicy:
    """A VLAProvider that closes the left gripper while holding both arms still."""

    def __init__(self, error=None):
        self.error = error
        self.instructions = []
        self.closed = False

    def predict(self, request):
        from alphaapollo.domains.robotics.runtime import RobotAction
        from alphaapollo.domains.robotics.tools.vla import VLAResult

        self.instructions.append(request.instruction)
        if self.error is not None:
            raise self.error
        observation = request.observation
        action = RobotAction(
            kind="eef_pose",
            arguments={
                "targets": {
                    arm: {
                        "position": list(observation.arms[arm].end_effector_position_m),
                        "quaternion_xyzw": list(observation.arms[arm].end_effector_quaternion_xyzw),
                        "gripper_closed": arm == "left",
                    }
                    for arm in dt.ARMS
                }
            },
            provenance={"provider": "fake-vla"},
        )
        # Re-predict every 4 actions, like a replanning chunk.
        return VLAResult(actions=(action,) * min(4, request.max_actions), provider="fake-vla")

    def close(self):
        self.closed = True


def _vla_tools(rig, error=None):
    from alphaapollo.domains.robotics.tools.vla import VLAActTool

    _, episode, _ = rig
    policy = FakePolicy(error)
    vla = VLAActTool(
        provider=policy,
        episode=episode,
        default_max_actions=dt.VLA_DEFAULT_ACTIONS,
        max_actions_limit=dt.VLA_MAX_ACTIONS,
        action_receipts=True,
    )
    tools = dt.DefaultToolset(
        episode, vla=vla, vla_task_instruction="native task instruction", provider=dt.TOOLSET_V1_ID
    )
    tools._start()
    return tools, policy


def test_vla_act_runs_the_policy_and_returns_a_toolset_receipt(rig):
    rpc, episode, _ = rig
    tools, policy = _vla_tools(rig)
    before = episode.status().episode_steps_used
    response, receipt = call(tools, "vla_act", max_actions=7)
    assert response.exit_code == 0, receipt
    assert set(receipt) == {"executed", "stop_reason", "steps_used", "arms"}
    assert receipt["executed"] is True and receipt["stop_reason"] == "max_actions"
    assert receipt["steps_used"] == 7 == episode.status().episode_steps_used - before
    assert set(receipt["arms"]["left"]) == {"pose", "opening_m"}
    assert list(response.cameras) == ["head", "left_wrist", "right_wrist"]
    # Omitted instruction: the policy gets the task's own instruction; written: that text.
    assert policy.instructions == ["native task instruction"] * 2
    call(tools, "vla_act", instruction="close the left gripper", max_actions=1)
    assert policy.instructions[-1] == "close the left gripper"
    assert not any(FORBIDDEN.search(key) for key in walk(receipt))
    assert "native task instruction" not in json.dumps(receipt)
    # Later moves keep the gripper command the policy left: left closed, right open.
    assert tools._closed == {"left": True, "right": False}
    _, start = call(tools, "observe")
    right = [{"arm": "right", "pose": start["arms"]["right"]["pose"]}]
    call(tools, "move", targets=right, max_steps=1)
    assert rpc.commanded == {"left": True, "right": False}


def test_vla_act_drops_a_partial_release_opening(rig):
    tools, _ = _vla_tools(rig)
    tools._partial["right"] = 0.5
    call(tools, "vla_act", max_actions=1)
    assert tools._partial == {}


def test_vla_act_reports_the_episode_step_budget(rig):
    tools, _ = _vla_tools(rig)
    _, receipt = call(tools, "vla_act", budget=3)
    assert receipt["stop_reason"] == "no_steps_left" and receipt["steps_used"] == 3


@pytest.mark.parametrize(
    "arguments, fragment",
    [
        ({"max_actions": 0}, "max_actions = 0 must be an integer from 1 to 100"),
        ({"max_actions": 101}, "max_actions = 101"),
        ({"max_actions": 5.0}, "max_actions = 5.0"),
        ({"max_actions": True}, "max_actions = True"),
        ({"instruction": " "}, "instruction must be a non-empty sentence"),
        ({"instruction": 3}, "instruction must be a non-empty sentence"),
        ({"instruction": "x" * 301}, "at most 300 characters"),
    ],
)
def test_vla_act_refuses_bad_arguments_before_the_policy_runs(rig, arguments, fragment):
    _, episode, _ = rig
    tools, policy = _vla_tools(rig)
    before = episode.status().episode_steps_used
    response, receipt = call(tools, "vla_act", **arguments)
    assert response.exit_code == 1 and receipt["executed"] is False
    assert receipt["error"].startswith("bad_argument") and fragment in receipt["error"]
    assert policy.instructions == [] and episode.status().episode_steps_used == before


def test_vla_act_policy_failure_is_a_receipt_without_private_details(rig):
    tools, policy = _vla_tools(rig, error=RuntimeError("policy service refused\nTraceback: secret"))
    response, receipt = call(tools, "vla_act", max_actions=5)
    assert response.exit_code == 1
    assert receipt["error"] == "policy_failed: policy service refused"
    assert receipt["executed"] is False and receipt["steps_used"] == 0
    assert "secret" not in json.dumps(receipt) and "secret" in response.stderr
    tools.close()
    tools.close()  # idempotent
    assert policy.closed


def test_a_toolset_without_a_policy_does_not_serve_vla_act(rig):
    _, episode, tools = rig
    with pytest.raises(ValueError, match="does not serve"):
        call(tools, "vla_act")
    with pytest.raises(ValueError, match="together"):
        dt.DefaultToolset(episode, vla=object())
    with pytest.raises(ValueError, match="non-empty"):
        dt.DefaultToolset(episode, vla=object(), vla_task_instruction=" ")


def _runner(adapter, **extra):
    from alphaapollo.domains.robotics.planning import RuntimeAgentEpisodeRunner

    return RuntimeAgentEpisodeRunner(
        adapter=adapter,
        load_artifact=lambda ref: b"",
        system_prompt=dt.system_prompt(VLA, general_tools=False),
        prediction_horizon=50,
        replan_steps=10,
        max_vla_actions=25,
        tool_timeout_s=None,
        runtime_max_turns=4,
        quarantine=None,
        tool_ids=dt.TOOL_IDS_BY_TOOLSET[VLA],
        toolset=VLA,
        **extra,
    )


def test_session_binds_the_common_vla_executor_to_the_vla_toolset(tmp_path):
    from alphaapollo.domains.robotics.planning import EpisodeInteraction
    from alphaapollo.domains.robotics.planning.methods._agentic.session import AgentEpisode
    from alphaapollo.domains.robotics.tools import RoboticsToolExecutor
    from alphaapollo.domains.robotics.tools.vla import VLAActTool, VLAResult

    rpc = GripperRPC()
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "artifacts"))
    robot_task, context = task(), EpisodeResetContext("apollo", 3, 7)
    reset = backend.reset(robot_task, context)
    interaction = EpisodeInteraction(
        backend=backend,
        task=robot_task,
        reset_context=context,
        reset=reset,
        observation=reset.observation,
        policy_horizon=500,
    )
    prompts = []

    def infer(*, observation, prompt):
        # A full prediction_horizon chunk; the provider exposes replan_steps of it.
        prompts.append(prompt)
        chunk = FakePolicy().predict(
            SimpleNamespace(instruction=prompt, observation=observation, max_actions=1)
        )
        return VLAResult(actions=chunk.actions * 50, provider="fake-vla")

    # The deployed policy declares the native RoboDojo layout; the common executor
    # checks it against the episode before any policy step.
    layout = backend.action_capabilities().native_layout
    session = _runner(SimpleNamespace(infer=infer, action_layout=layout))
    assert [spec.tool_id for spec in session.tool_specs()] == list(dt.TOOL_IDS_BY_TOOLSET[VLA])
    assert session.tool_spec_by_id("vla_act") is dt.VLA_ACT_SPEC
    stage = AgentEpisode(session, interaction)
    try:
        environment = stage._build_environment()
        environment._episode.reset()
        toolset = environment._toolset
        assert isinstance(toolset._vla, RoboticsToolExecutor)
        inner = toolset._vla._executors["vla_act"]
        assert isinstance(inner, VLAActTool) and inner.action_receipts
        assert (inner.default_max_actions, inner.max_actions_limit) == (
            dt.VLA_DEFAULT_ACTIONS,
            dt.VLA_MAX_ACTIONS,
        )
        response = toolset.execute(
            ToolRequest(call_id="v", tool_id="vla_act", arguments={"max_actions": 12}),
            ExecutionContext(session_id="v"),
        )
        assert response.exit_code == 0, response.public_receipt
        assert response.public_receipt["steps_used"] == 12
        assert response.public_receipt["stop_reason"] == "max_actions"
        # Replanning every 10 actions; the policy got the task's own instruction.
        assert prompts == [robot_task.instruction] * 2
    finally:
        stage.close()
        backend.close()


@pytest.mark.parametrize(
    "extra",
    [
        {"vla_action_receipts": True},
        {"require_original_vla_instruction": True},
        {"min_vla_actions": 5},
    ],
)
def test_session_refuses_the_generic_vla_options_with_the_toolset(extra):
    with pytest.raises(ValueError, match="toolset owns vla_act"):
        _runner(SimpleNamespace(infer=lambda **_: None), **extra)


_IDENTITY = {"checkpoint_sha256": "d" * 64, "config": "pi05_arx", "implementation": "shared"}
_SERVICE = {"port": 1, "checkpoint_sha256": "d" * 64, "identity": _IDENTITY}


def test_session_takes_a_vla_service_only_with_the_vla_toolset():
    session = _runner(SimpleNamespace(infer=lambda **_: None), vla_service=_SERVICE)
    assert session._vla_service == _SERVICE
    with pytest.raises(ValueError, match="needs port, checkpoint_sha256 and identity"):
        _runner(SimpleNamespace(infer=lambda **_: None), vla_service={"port": 1})
    from alphaapollo.domains.robotics.planning import RuntimeAgentEpisodeRunner

    with pytest.raises(ValueError, match="only allowed with a vla_act toolset"):
        RuntimeAgentEpisodeRunner(
            adapter=None,
            load_artifact=lambda ref: b"",
            system_prompt=dt.system_prompt(dt.TOOLSET_V1_1_ID, general_tools=False),
            prediction_horizon=50,
            replan_steps=10,
            max_vla_actions=25,
            tool_timeout_s=None,
            runtime_max_turns=4,
            quarantine=None,
            tool_ids=dt.TOOL_IDS,
            toolset=dt.TOOLSET_V1_1_ID,
            vla_service=_SERVICE,
        )


class _Client:
    def __init__(self, metadata):
        self.metadata = metadata
        self._ws = SimpleNamespace(close_timeout=None, close=self._close)
        self.closed = False

    def get_server_metadata(self):
        return dict(self.metadata)

    def _close(self):
        self.closed = True


_METADATA = {
    "checkpoint": "/data/somewhere/59999",
    "checkpoint_sha256": "d" * 64,
    "config": "pi05_arx",
    "backend": "OpenPI/JAX",
    "implementation": "native_harness_shared_v1",
    "harness_revision": "h" * 40,
    "action_horizon": 50,
    "action_dim": 14,
    "policy_rng_seed": 0,
    "max_batch": 4,
    "session_id": "s1",
    "service_id": "abc",
}


def test_shared_policy_identity_names_the_checkpoint_not_the_location(monkeypatch):
    from alphaapollo.domains.robotics.policy.serving import robodojo

    clients = []

    def connect(*, host, port, startup_timeout_s):
        assert (host, port) == ("127.0.0.1", 18830) and startup_timeout_s == 20.0
        clients.append(_Client(_METADATA))
        return clients[-1]

    monkeypatch.setattr(robodojo, "connect_robodojo_policy", connect)
    identity = robodojo.shared_policy_identity(port=18830, checkpoint_sha256="d" * 64)
    assert identity == {key: _METADATA[key] for key in robodojo.SHARED_POLICY_IDENTITY_KEYS}
    assert "checkpoint" not in identity and "service_id" not in identity
    assert clients[0].closed  # the probe's session is closed; no inference ran


@pytest.mark.parametrize(
    "change, fragment",
    [
        ({"checkpoint_sha256": "e" * 64}, "different checkpoint"),
        ({"implementation": "native_harness_v1"}, "shared harness service"),
        ({"max_batch": 1}, "max_batch"),
        ({"session_id": None}, "did not assign a session"),
    ],
)
def test_shared_policy_identity_refuses_a_different_service(monkeypatch, change, fragment):
    from alphaapollo.domains.robotics.policy.serving import robodojo

    client = _Client({**_METADATA, **change})
    monkeypatch.setattr(robodojo, "connect_robodojo_policy", lambda **_: client)
    with pytest.raises(robodojo.SharedPolicyServiceError, match=fragment):
        robodojo.shared_policy_identity(port=18830, checkpoint_sha256="d" * 64)
    assert client.closed


def test_shared_policy_identity_refuses_a_dead_service(monkeypatch):
    from alphaapollo.domains.robotics.policy.serving import robodojo

    def connect(**_):
        raise TimeoutError("RoboDojo policy startup exceeded 20s")

    monkeypatch.setattr(robodojo, "connect_robodojo_policy", connect)
    with pytest.raises(robodojo.SharedPolicyServiceError, match="not usable: RoboDojo policy"):
        robodojo.shared_policy_identity(port=18830, checkpoint_sha256="d" * 64)


def test_episode_start_refuses_a_dead_or_swapped_vla_service(monkeypatch):
    from alphaapollo.domains.robotics.planning.methods._agentic.session import AgentEpisode
    from alphaapollo.domains.robotics.policy.serving import robodojo

    reply = {"identity": dict(_IDENTITY)}

    def probe(*, port, checkpoint_sha256):
        assert (port, checkpoint_sha256) == (1, "d" * 64)
        if reply["identity"] is None:
            raise robodojo.SharedPolicyServiceError("shared VLA service on port 1 is not usable")
        return reply["identity"]

    monkeypatch.setattr(robodojo, "shared_policy_identity", probe)

    def episode(service):
        return SimpleNamespace(_session=SimpleNamespace(_vla_service=service))

    AgentEpisode._check_vla_service(episode(_SERVICE))
    AgentEpisode._check_vla_service(episode(None))
    reply["identity"] = {**_IDENTITY, "config": "another"}
    with pytest.raises(robodojo.SharedPolicyServiceError, match="this run started with"):
        AgentEpisode._check_vla_service(episode(_SERVICE))
    reply["identity"] = None
    with pytest.raises(robodojo.SharedPolicyServiceError, match="not usable"):
        AgentEpisode._check_vla_service(episode(_SERVICE))
