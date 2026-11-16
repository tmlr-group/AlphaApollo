"""Explicit tool admission, original deadlines and genuine ref consumers; no models."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload
from alphaapollo.domains.robotics.tools.locate_tool import LocatePolicy, LocateTools
from alphaapollo.tool_execution.tools import ExecutionContext, ToolRequest
from tests.unit.common.execution.robotics.test_locate import Episode, observation


class PausedEpisode(Episode):
    def __init__(self):
        super().__init__()
        self.steps = 0
        self.done = False

    def status(self):
        return SimpleNamespace(episode_steps_used=self.steps, done=self.done)


def setup_tool(**policy_kwargs):
    now = [10.0]
    e = PausedEpisode()
    policy = LocatePolicy(
        frame="test_world",
        depth_uncertainty_m=0.002,
        max_reference_uncertainty_m=0.1,
        motion_model="step_locked",
        **policy_kwargs,
    )
    t = LocateTools(e, policy=policy, deadline_monotonic=1010, clock=lambda: now[0])
    return t, e, now


def call(t, **args):
    r = t.execute(
        ToolRequest(
            call_id="l",
            tool_id="locate",
            arguments={"method": "point", "camera": "a", "pixel": [50, 40], **args},
        ),
        ExecutionContext(session_id="l", timeout_s=2),
    )
    return r, json.loads(r.stdout)


def test_real_geometry_tool_receipt_and_500s_paused_model_wait():
    t, e, now = setup_tool()
    response, out = call(t)
    assert response.exit_code == 0 and out["status"] == "measured"
    assert out["simulator_steps_executed"] == 0
    ref = out["reference"]
    assert "expires_at_monotonic" not in ref
    assert t.resolve(ref["ref_id"], e.observe())["expires_at_monotonic"] == 1010
    now[0] += 500
    assert t.resolve(ref["ref_id"], e.observe())["point_m"] == (-0.1, 0.0, 2.0)
    assert json.loads(json.dumps(agent_tool_response_payload(response)["result"])) == out


def test_live_operator_age_and_original_deadline_remain_hard():
    t, e, now = setup_tool(max_age_s=3)
    _, out = call(t)
    now[0] += 4
    with pytest.raises(ValueError):
        t.resolve(out["reference"]["ref_id"], e.observe())
    now[0] = 1009
    _, out = call(t)
    assert "expires_at_monotonic" not in out["reference"]
    assert t.resolve(out["reference"]["ref_id"], e.observe())["expires_at_monotonic"] == 1010
    now[0] = 1010
    with pytest.raises(ValueError):
        t.resolve(out["reference"]["ref_id"], e.observe())
    assert call(t)[0].exit_code


@pytest.mark.parametrize("mutate", ["step", "observation", "terminal", "close", "foreign"])
def test_stale_or_wrong_episode_references_rejected(mutate):
    t, e, now = setup_tool()
    _, out = call(t)
    ref = out["reference"]["ref_id"]
    if mutate == "step":
        e.steps += 1
    elif mutate == "observation":
        e.current = observation("later")
    elif mutate == "terminal":
        e.done = True
    elif mutate == "close":
        t.close()
    elif mutate == "foreign":
        t = setup_tool()[0]
    with pytest.raises(ValueError):
        t.resolve(ref, e.observe())


def test_operator_uncertainty_bound_rejected_at_consumption():
    t, e, _ = setup_tool()
    t.references.policy = replace(t.policy, max_reference_uncertainty_m=0.00001)
    _, out = call(t)
    with pytest.raises(ValueError, match="uncertainty"):
        t.resolve(out["reference"]["ref_id"], e.observe())


@pytest.mark.parametrize(
    "kwargs", [{"motion_model": "live"}, {"frame": ""}, {"methods": ["fake"]}, {"max_age_s": True}]
)
def test_invalid_operator_policy(kwargs):
    data = dict(
        frame="world",
        depth_uncertainty_m=0.001,
        max_reference_uncertainty_m=0.1,
        motion_model="step_locked",
    )
    with pytest.raises((ValueError, TypeError)):
        LocatePolicy(**{**data, **kwargs})


def test_model_cannot_override_ttl_policy_or_supply_inline_xyz():
    t, e, _ = setup_tool()
    for extra in [
        {"ttl_s": 999},
        {"frame": "world"},
        {"point_m": [0, 0, 0]},
        {"method": "segment", "query": "x"},
    ]:
        response, out = call(t, **extra)
        assert response.exit_code and out["reference"] is None


def test_private_error_never_projected_to_planner():
    t, e, _ = setup_tool()

    def bad(**kwargs):
        raise RuntimeError("SECRET_PRIVATE_WORKER_PATH")

    e.camera_metadata = bad
    response, out = call(t)
    assert response.exit_code and "SECRET_PRIVATE_WORKER_PATH" in response.stderr
    assert "SECRET_PRIVATE_WORKER_PATH" not in json.dumps(agent_tool_response_payload(response))


def test_unexpected_read_motion_counted_and_rejected():
    t, e, _ = setup_tool()
    real = e.back_project

    def moved(**kwargs):
        result = real(**kwargs)
        e.steps += 1
        return result

    e.back_project = moved
    response, out = call(t)
    assert response.exit_code and out["reference"] is None
    assert out["simulator_steps_executed"] == 1


class MaskProvider:
    def __init__(self, episode, count=1):
        self.episode = episode
        self.count = count
        self.calls = 0
        self.closes = 0

    def inspect(self, request):
        from alphaapollo.domains.robotics.tools.perception import PerceptionResult

        self.calls += 1
        return PerceptionResult(
            provider="constructed-mask-provider",
            items=tuple(
                {
                    "label": "PRIVATE_PROVIDER_LABEL",
                    "grounding_pixels": [[49, 40], [50, 40], [51, 40]],
                    "score": 0.9,
                    "box": [49, 39, 51, 41],
                }
                for _ in range(self.count)
            ),
            metadata={
                "source_artifact_id": self.episode.observe().rgb_views[0].artifact_ref.id,
                "camera": "a",
                "pixel_frame": "planner_visible",
                "input_transform": "identity",
                "frame": {"width": 101, "height": 81},
            },
        )

    def close(self):
        self.closes += 1


def segment(t, **args):
    r = t.execute(
        ToolRequest(
            call_id="segment",
            tool_id="locate",
            arguments={"method": "segment", "camera": "a", "query": "visible shape", **args},
        ),
        ExecutionContext(session_id="segment", timeout_s=2),
    )
    return r, json.loads(r.stdout)


def mask_tool(count=1):
    e = PausedEpisode()
    provider = MaskProvider(e, count)
    policy = LocatePolicy(
        frame="test_world",
        depth_uncertainty_m=0.002,
        max_reference_uncertainty_m=0.1,
        motion_model="step_locked",
        methods=("segment",),
    )
    t = LocateTools(e, policy=policy, deadline_monotonic=100, clock=lambda: 10, provider=provider)
    return t, provider


def test_actual_provider_mask_consumption_uses_single_forward_and_safe_receipt():
    t, p = mask_tool()
    response, out = segment(t)
    assert response.exit_code == 0, out
    assert p.calls == 1 and out["reference"]["method"] == "mask_surface"
    assert "PRIVATE_PROVIDER_LABEL" not in json.dumps(agent_tool_response_payload(response))
    t.close()
    t.close()
    assert p.closes == 1


def test_ambiguous_instances_require_explicit_selection_before_reference():
    t, p = mask_tool(2)
    response, out = segment(t)
    assert not response.exit_code and out["status"] == "ambiguous" and out["reference"] is None
    assert len(out["matches"]) == 2 and p.calls == 1
    response, out = segment(t, instance_index=1)
    assert not response.exit_code and out["selected_index"] == 1 and p.calls == 2


def test_provider_observation_change_cannot_issue_a_current_reference():
    t, p = mask_tool()
    inspect = p.inspect

    def changed(request):
        result = inspect(request)
        p.episode.current = observation("later")
        return result

    p.inspect = changed
    response, out = segment(t)
    assert response.exit_code and out["code"] == "observation_changed" and out["reference"] is None


def test_calibrated_two_view_never_reads_simulator_depth(monkeypatch):
    tool, episode, _ = setup_tool(methods=("two_view",))
    monkeypatch.setattr(episode, "back_project", lambda **kwargs: pytest.fail("depth read"))
    response, receipt = call(
        tool, method="two_view", pixel=[55, 40], second_camera="b", second_pixel=[45, 40]
    )
    assert response.exit_code == 0
    assert receipt["reference"]["point_m"] == pytest.approx([0, 0, 2])


def test_locate_issues_refs_across_more_than_128_observations():
    tool, episode, _ = setup_tool()
    for i in range(129):
        episode.current = observation(str(i))
        response, result = call(tool)
        assert response.exit_code == 0, (i, result)
    assert tool.resolve(result["reference"]["ref_id"], episode.current)["issued_step"] == 0


@pytest.mark.parametrize(
    "method,coordinates",
    [
        ("point", {"pixel": [50, 40]}),
        ("box", {"box": [49, 39, 51, 41]}),
        ("two_view", {"pixel": [55, 40], "second_pixel": [45, 40]}),
        ("segment", {"instance_index": 1}),
    ],
)
def test_locate_integer_arguments_follow_json_schema(method, coordinates):
    if method == "segment":
        tool, _ = mask_tool(2)
        args = {"query": "visible shape"}
    else:
        tool, _, _ = setup_tool()
        args = {"second_camera": "b"} if method == "two_view" else {}

    def measure(fields):
        response = tool.execute(
            ToolRequest(
                call_id="coords",
                tool_id="locate",
                arguments={"method": method, "camera": "a", **args, **fields},
            ),
            ExecutionContext(session_id="coords"),
        )
        return response.exit_code, json.loads(response.stdout)

    code, baseline = measure(coordinates)
    assert code == 0
    integral = {
        key: [float(v) for v in value] if isinstance(value, list) else float(value)
        for key, value in coordinates.items()
    }
    code, receipt = measure(integral)
    assert code == 0, receipt
    assert receipt["reference"]["point_m"] == baseline["reference"]["point_m"]
    for key, value in integral.items():
        fractional = [value[0] + 0.5, *value[1:]] if isinstance(value, list) else value + 0.5
        code, receipt = measure({**integral, key: fractional})
        assert code and receipt["code"] == "invalid_arguments"
