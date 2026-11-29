"""Shared observation recall stores exactly the public feedback shown to the model."""

import base64
import io
import json

import alphacore.execution.tools.mcp_content as mcp_content
import pytest
from PIL import Image

from alphaapollo.reasoning.agents.observation_history import ObservationHistory
from alphaapollo.reasoning.agents.observation_history import (
    ObservationHistory as CodexObservationHistory,
)


def test_codex_compatibility_import_is_shared_observation_history():
    assert CodexObservationHistory is ObservationHistory


def _image_block():
    # Deliberately asymmetric: any rotation or mirroring changes delivered pixels.
    image = Image.new("RGB", (2, 2))
    image.putdata([(255, 0, 0), (0, 255, 0), (0, 0, 255), (20, 30, 40)])
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return {
        "type": "image",
        "mimeType": "image/png",
        "data": base64.b64encode(stream.getvalue()).decode(),
    }


def _recall(blocks):
    return json.loads(blocks[-1]["text"])["observation_recall"]


def test_recall_preserves_exact_oriented_bytes_and_public_text(tmp_path):
    image = _image_block()
    blocks = [{"type": "text", "text": '{"visible_views":["agentview"]}'}, image]
    result = ObservationHistory(tmp_path).record(blocks)
    assert result[:-1] == blocks
    recall = _recall(result)
    assert recall == {
        "observation_index": 0,
        "index_path": "observations/history.jsonl",
        "record_path": "observations/000000/observation.json",
        "image_paths": ["observations/000000/image-0.png"],
    }
    assert (tmp_path / recall["image_paths"][0]).read_bytes() == base64.b64decode(image["data"])
    record_text = (tmp_path / recall["record_path"]).read_text()
    record = json.loads(record_text)
    assert record["content"][0] == blocks[0]
    assert record["content"][1]["path"] == recall["image_paths"][0]
    index_text = (tmp_path / recall["index_path"]).read_text()
    assert json.loads(index_text) == recall
    assert image["data"] not in record_text + index_text
    assert str(tmp_path) not in result[-1]["text"] + record_text + index_text


def test_each_feedback_and_episode_has_independent_records(tmp_path):
    first_workspace = tmp_path / "episode-one"
    second_workspace = tmp_path / "episode-two"
    first_workspace.mkdir()
    second_workspace.mkdir()
    first = ObservationHistory(first_workspace)
    second = ObservationHistory(second_workspace)
    a = _recall(first.record([_image_block(), _image_block()]))
    b = _recall(first.record([{"type": "text", "text": "terminal"}]))
    c = _recall(second.record([{"type": "text", "text": "different seed"}]))
    assert (a["observation_index"], b["observation_index"], c["observation_index"]) == (0, 1, 0)
    assert len(a["image_paths"]) == 2
    assert b["image_paths"] == c["image_paths"] == []
    assert (first_workspace / a["record_path"]).exists()
    assert "different seed" not in (first_workspace / b["record_path"]).read_text()
    assert len((first_workspace / a["index_path"]).read_text().splitlines()) == 2
    assert len((second_workspace / c["index_path"]).read_text().splitlines()) == 1
    with pytest.raises(FileExistsError):
        ObservationHistory(first_workspace)


@pytest.mark.parametrize(
    "blocks",
    [
        [],
        [{"type": "text", "text": None}],
        [{"type": "image", "mimeType": "image/png", "data": "not base64"}],
        [{"type": "image", "mimeType": "image/../../escape", "data": "eA=="}],
        [{"type": "resource", "uri": "private-file"}],
    ],
)
def test_malformed_content_leaves_no_partial_record(tmp_path, blocks):
    history = ObservationHistory(tmp_path)
    with pytest.raises((TypeError, ValueError)):
        history.record(blocks)
    assert list((tmp_path / "observations").iterdir()) == [tmp_path / "observations/history.jsonl"]
    assert (tmp_path / "observations/history.jsonl").read_bytes() == b""
    assert _recall(history.record([{"type": "text", "text": "valid"}]))["observation_index"] == 0


def test_recall_metadata_also_respects_shared_content_limits(tmp_path, monkeypatch):
    history = ObservationHistory(tmp_path)
    monkeypatch.setattr(mcp_content, "_MAX_CONTENT_BLOCKS", 1)
    with pytest.raises(ValueError, match="block-count limit"):
        history.record([{"type": "text", "text": "valid but no space for recall"}])
    assert not (tmp_path / "observations/000000").exists()


def test_existing_record_is_never_overwritten(tmp_path):
    history = ObservationHistory(tmp_path)
    occupied = tmp_path / "observations/000000"
    occupied.mkdir()
    marker = occupied / "observation.json"
    marker.write_text("existing")
    with pytest.raises(FileExistsError):
        history.record([{"type": "text", "text": "new"}])
    assert marker.read_text() == "existing"
    assert (tmp_path / "observations/history.jsonl").read_bytes() == b""


@pytest.mark.parametrize("target", ["observations", "record", "index"])
def test_symlinks_cannot_redirect_record_writes(tmp_path, target):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "private.txt"
    marker.write_text("private")
    if target == "observations":
        (workspace / "observations").symlink_to(outside, target_is_directory=True)
        with pytest.raises(FileExistsError):
            ObservationHistory(workspace)
    else:
        history = ObservationHistory(workspace)
        if target == "record":
            (workspace / "observations/000000").symlink_to(outside, target_is_directory=True)
        else:
            index = workspace / "observations/history.jsonl"
            index.unlink()
            index.symlink_to(marker)
        with pytest.raises(OSError):
            history.record([{"type": "text", "text": "new"}])
    assert marker.read_text() == "private"
    assert sorted(p.name for p in outside.iterdir()) == ["private.txt"]


def test_replacing_history_index_is_rejected_before_record_creation(tmp_path):
    history = ObservationHistory(tmp_path)
    index = tmp_path / "observations/history.jsonl"
    index.rename(index.with_suffix(".original"))
    index.write_text("replacement")
    with pytest.raises(ValueError, match="index was replaced"):
        history.record([{"type": "text", "text": "new"}])
    assert index.read_text() == "replacement"
    assert not (tmp_path / "observations/000000").exists()


def test_workspace_symlink_is_rejected(tmp_path):
    actual = tmp_path / "actual"
    actual.mkdir()
    link = tmp_path / "link"
    link.symlink_to(actual, target_is_directory=True)
    with pytest.raises(ValueError, match="must not be a symlink"):
        ObservationHistory(link)
    assert list(actual.iterdir()) == []
