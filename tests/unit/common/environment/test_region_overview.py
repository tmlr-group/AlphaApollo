"""locate_objects feedback: the measured view with numbered regions."""

import base64
import io
import json

from alphacore.artifacts.schemas import ArtifactRef
from alphacore.environments.robotics.schemas import PublicRobotObservation, PublicRobotRGBView
from PIL import Image

from alphaapollo.domains.robotics.environment.projection import region_overview_blocks
from alphaapollo.tool_execution.tools import ToolResponse


def _observation(tmp_path):
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (10, 20, 30)).save(buffer, format="PNG")
    ref = ArtifactRef(id="frame", hash="frame", type="image/png")
    view = PublicRobotRGBView(name="fixed_camera", role="fixed_camera", artifact_ref=ref)
    return PublicRobotObservation(rgb_views=(view,)), {"frame": buffer.getvalue()}


def _outcome(tool_id="locate_objects", exit_code=0, regions=None):
    payload = {"camera": "fixed_camera", "regions": regions or []}
    return ToolResponse(
        call_id="c", tool_id=tool_id, stdout=json.dumps(payload), exit_code=exit_code
    )


def test_regions_are_drawn_on_an_enlarged_copy_of_the_measured_view(tmp_path):
    observation, store = _observation(tmp_path)
    region = {"id": 3, "bbox": [10, 12, 20, 22], "size_m": [0.08, 0.08, 0.005]}

    blocks = region_overview_blocks(
        observation, lambda ref: store[ref.id], _outcome(regions=[region])
    )

    assert blocks is not None and [block["type"] for block in blocks] == ["text", "image_url"]
    assert "NUMBERED REGIONS" in blocks[0]["text"]
    data = base64.b64decode(blocks[1]["image_url"]["url"].split(",", 1)[1])
    with Image.open(io.BytesIO(data)) as image:
        band = image.height - 96  # the caption band drawn above the frame
        assert band > 0 and image.width >= 128
        assert image.getpixel((18, band + 30)) == (255, 0, 255)  # the box outline, scaled 2x
        assert image.getpixel((100, band + 80)) == (10, 20, 30)  # the scene is unchanged


def test_small_raised_regions_get_a_close_up_tile_each(tmp_path):
    observation, store = _observation(tmp_path)
    regions = [
        {"id": 1, "bbox": [10, 12, 20, 22], "size_m": [0.04, 0.02, 0.016], "long_axis_yaw_deg": 40},
        {"id": 2, "bbox": [30, 12, 40, 22], "size_m": [0.03, 0.03, 0.02]},
        {"id": 3, "bbox": [0, 60, 64, 96], "size_m": [0.3, 0.1, 0.03], "touches_image_edge": True},
    ]

    blocks = region_overview_blocks(
        observation, lambda ref: store[ref.id], _outcome(regions=regions)
    )

    assert [block["type"] for block in blocks] == ["text", "image_url", "text", "image_url"]
    assert "CLOSE-UPS" in blocks[0]["text"] and "NUMBERED REGIONS" in blocks[2]["text"]
    data = base64.b64decode(blocks[1]["image_url"]["url"].split(",", 1)[1])
    with Image.open(io.BytesIO(data)) as image:
        band = image.height - 168
        assert band > 0  # caption band
        assert image.getpixel((2 * 168 + 3, band + 80)) != (0, 0, 0)  # second tile present
        assert image.width < 3 * 168 or image.getpixel((2 * 168 + 20, band + 80)) == (0, 0, 0)


def test_a_turned_tile_is_labelled_with_its_turn(tmp_path):
    observation, store = _observation(tmp_path)
    regions = [
        {"id": 1, "bbox": [10, 12, 20, 22], "size_m": [0.04, 0.02, 0.016], "long_axis_yaw_deg": 40},
        {"id": 2, "bbox": [30, 12, 40, 22], "size_m": [0.03, 0.03, 0.02]},
    ]

    blocks = region_overview_blocks(
        observation, lambda ref: store[ref.id], _outcome(regions=regions)
    )

    assert "needs a turn of" in blocks[0]["text"]
    data = base64.b64decode(blocks[1]["image_url"]["url"].split(",", 1)[1])
    with Image.open(io.BytesIO(data)) as image:
        band = image.height - 168
        magenta = (255, 0, 255)
        # "1  turned +50" draws a long label box; the unturned "2" only a short one.
        assert image.getpixel((60, band + 3)) == magenta
        assert image.getpixel((168 + 4 + 60, band + 3)) != magenta


def test_fresh_identities_are_listed_for_measured_regions_only(tmp_path):
    observation, store = _observation(tmp_path)
    regions = [
        {"id": 1, "bbox": [10, 12, 20, 22], "size_m": [0.04, 0.02, 0.016], "long_axis_yaw_deg": 40},
    ]
    seen = []

    def identify(sheet):
        seen.append(sheet)
        return {1: "digit 1", 9: "not measured"}

    blocks = region_overview_blocks(
        observation, lambda ref: store[ref.id], _outcome(regions=regions), identify=identify
    )

    assert len(seen) == 1 and blocks[2]["type"] == "text"
    assert "1: digit 1" in blocks[2]["text"] and "not measured" not in blocks[2]["text"]


def test_other_outcomes_keep_the_ordinary_feedback_views(tmp_path):
    observation, store = _observation(tmp_path)
    load = lambda ref: store[ref.id]  # noqa: E731

    assert region_overview_blocks(observation, load, _outcome(regions=[])) is None
    assert region_overview_blocks(observation, load, _outcome(tool_id="back_project")) is None
    assert region_overview_blocks(observation, load, _outcome(exit_code=1)) is None
    assert region_overview_blocks(observation, load, None) is None


def test_a_pick_place_result_carrying_a_fresh_map_is_shown_the_same_way(tmp_path):
    observation, store = _observation(tmp_path)
    region = {"id": 3, "bbox": [10, 12, 20, 22], "size_m": [0.08, 0.08, 0.005]}

    blocks = region_overview_blocks(
        observation, lambda ref: store[ref.id], _outcome(tool_id="pick_place", regions=[region])
    )

    assert blocks is not None and "NUMBERED REGIONS" in blocks[0]["text"]
    # A pick_place result without a map keeps the ordinary feedback views.
    assert (
        region_overview_blocks(
            observation, lambda ref: store[ref.id], _outcome(tool_id="pick_place")
        )
        is None
    )
