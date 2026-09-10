"""Constructed image fixtures exercise snapshot identity, orientation and bounds."""

import base64
import io
import json

import pytest
from PIL import Image

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.environment.robotics._observation_tools import ObservationTools
from alphaapollo.common.execution.robotics import PublicRobotObservation, PublicRobotRGBView
from alphaapollo.common.execution.tools.base import ToolRequest


def observation(orientation=None):
    return PublicRobotObservation(
        rgb_views=(
            PublicRobotRGBView(
                name="fixed_camera",
                role="fixed_camera",
                orientation=orientation,
                artifact_ref=ArtifactRef(id="a" * 64, type="image/png", created_by="test"),
            ),
        )
    )


def png():
    image = Image.new("RGB", (2, 2), "blue")
    image.putpixel((0, 0), (255, 0, 0))
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def call(history, name="review_history", **arguments):
    return history.execute(ToolRequest(call_id="test", tool_id=name, arguments=arguments))


@pytest.mark.parametrize(
    "orientation,bbox",
    [
        (None, [0, 0, 0.5, 0.5]),
        ("raw", [0, 0.5, 0.5, 1]),
        ("rotate_180", [0.5, 0, 1, 0.5]),
    ],
)
def test_crop_uses_planner_coordinates(orientation, bbox):
    source = png()
    history = ObservationTools(lambda _: source)
    history.record(observation(orientation), 0)
    result, blocks = call(
        history, "inspect_image", observation_id=0, camera="fixed_camera", bbox=bbox
    )
    assert result.exit_code == 0
    data = base64.b64decode(blocks[-1]["image_url"]["url"].split(",")[1])
    with Image.open(io.BytesIO(data)) as image:
        assert image.size == (512, 512)
        assert image.getpixel((250, 250)) == (255, 0, 0)
    assert source == png()


def test_history_is_bounded_and_readonly_calls_do_not_evict():
    history = ObservationTools(lambda _: png())
    for step in range(40):
        assert history.record(observation(), step) == step
    for _ in range(50):
        assert history.record(observation(), 39) == 39
        result, _ = call(history)
    assert json.loads(result.stdout)["available_ids"] == list(range(8, 40))
    result, _ = call(history, "inspect_image", observation_id=0, camera="fixed_camera")
    assert result.exit_code == 1
    assert "available" in result.stdout
    history.close()
    assert json.loads(call(history)[0].stdout)["available_ids"] == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"observation_ids": []},
        {"observation_ids": [0, 0], "camera": "fixed_camera"},
        {"observation_ids": [True], "camera": "fixed_camera"},
        {"observation_ids": [0]},
        {"camera": "fixed_camera"},
        {"observation_ids": [0], "camera": "missing"},
    ],
)
def test_invalid_history_requests_are_recoverable(arguments):
    history = ObservationTools(lambda _: png())
    history.record(observation(), 0)
    result, blocks = call(history, **arguments)
    assert result.exit_code == 1
    assert not blocks


@pytest.mark.parametrize(
    "bbox", [[0, 0, 0, 1], [1, 0, 0, 1], [-1, 0, 1, 1], [0, 0, 2, 1], [False, 0, 1, 1], [0, 1]]
)
def test_invalid_crop_is_recoverable(bbox):
    history = ObservationTools(lambda _: png())
    history.record(observation(), 0)
    result, blocks = call(
        history, "inspect_image", observation_id=0, camera="fixed_camera", bbox=bbox
    )
    assert result.exit_code == 1
    assert not blocks


def test_history_resolves_the_old_artifact_and_labels_steps():
    loaded = []

    def load(ref):
        loaded.append(ref.id)
        return png()

    history = ObservationTools(load)
    history.record(observation(), 0)
    history.record(PublicRobotObservation(), 100, ToolRequest(call_id="act", tool_id="vla_act"))
    response, blocks = call(history, observation_ids=[0], camera="fixed_camera")
    assert response.exit_code == 0
    assert loaded == ["a" * 64]
    assert "step 0" in blocks[0]["text"]
    assert json.loads(response.stdout)["frames"][0]["episode_steps_used"] == 0


def test_missing_artifact_and_aggregate_image_limit(monkeypatch):
    history = ObservationTools(lambda _: b"")
    history.record(observation(), 0)
    assert call(history, observation_ids=[0], camera="fixed_camera")[0].exit_code == 1
    monkeypatch.setattr(
        "alphaapollo.common.environment.robotics._observation_tools.MAX_MODEL_PROJECTED_CONTENT_CHARS",
        10,
    )
    history = ObservationTools(lambda _: png())
    history.record(observation(), 0)
    response, blocks = call(history, observation_ids=[0], camera="fixed_camera")
    assert response.exit_code == 1
    assert not blocks
