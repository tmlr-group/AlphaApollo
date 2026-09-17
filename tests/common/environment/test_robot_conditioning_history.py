"""Agent conditioning snapshots extend trusted prefixes without rereading old frames."""

import json
from dataclasses import replace

import pytest

from alphaapollo.common.environment.robotics._observation_tools import ObservationTools
from alphaapollo.common.execution.robotics.history import History, Prefix
from alphaapollo.common.execution.tools.base import ToolRequest
from tests.common.execution.robotics.test_robot_history import frame, reference


def observation(source, *, plain=False):
    public = Prefix(source, public=True)
    return replace(
        public[-1],
        history=tuple(public) if plain else public,
        episode_id=source.episode_id,
        exec_start_idx=source.exec_start_idx,
        history_digest=source.digest,
    )


def source(count=40, *, episode="episode"):
    front, wrist = reference("front"), reference("wrist")
    return History(
        episode, 39, [frame(front, wrist, index) for index in range(count)], [front, wrist]
    )


def test_full_horizon_records_each_trusted_frame_once_and_preserves_listing(monkeypatch):
    history = source(1341)
    snapshots = [observation(history.prefix(count)) for count in [*range(40, 1341, 16), 1341]]
    accesses = []
    original = Prefix.__getitem__

    def read(self, index):
        if self.public and isinstance(index, int):
            accesses.append(index)
        return original(self, index)

    monkeypatch.setattr(Prefix, "__getitem__", read)
    tools = ObservationTools(None)
    for snapshot in snapshots:
        assert tools.record(snapshot, len(snapshot.history) - 40) == len(snapshot.history) - 1
    assert accesses == list(range(1341))
    accesses.clear()
    tools.record(snapshots[-1], 1301)
    assert accesses == []
    response, blocks = tools.execute(ToolRequest("review", "review_history"))
    assert json.loads(response.stdout) == {"available_ids": list(range(1341)), "frames": []}
    assert blocks == ()


@pytest.mark.parametrize("plain", [False, True])
@pytest.mark.parametrize("mutation", ["frame", "artifact", "truncate", "start", "episode"])
def test_changed_history_is_rejected_without_replacing_retained_snapshots(plain, mutation):
    history = source(42)
    tools = ObservationTools(None)
    tools.record(observation(history, plain=plain), 2)
    values = history.to_dict()["frames"]
    refs = list(history.refs)
    episode, start = history.episode_id, history.exec_start_idx
    if mutation == "frame":
        values[0]["state"][0] += 1
    elif mutation == "artifact":
        refs[0].location = "changed"
    elif mutation == "truncate":
        values.pop()
    elif mutation == "start":
        start -= 1
    else:
        episode = "other"
    changed = History(episode, start, values, refs)
    # The stale claimed digest must never hide a changed ordinary tuple.
    value = observation(changed, plain=plain)
    if plain:
        value = replace(value, history_digest=history.digest)
    with pytest.raises(ValueError, match="public history"):
        tools.record(value, 2)
    response, _ = tools.execute(ToolRequest("review", "review_history"))
    assert len(json.loads(response.stdout)["available_ids"]) == 42


def test_plain_tuple_snapshot_does_not_alias_mutable_artifact_handles():
    value = observation(source(), plain=True)
    tools = ObservationTools(None)
    tools.record(value, 0)
    value.history[0].rgb_views[0].artifact_ref.location = "rewritten-after-record"
    with pytest.raises(ValueError, match="changed"):
        tools.record(value, 0)


def test_close_clears_prefix_and_allows_a_new_episode():
    tools = ObservationTools(None)
    tools.record(observation(source(42)), 2)
    tools.close()
    tools.record(observation(source(40, episode="second")), 0)
    response, _ = tools.execute(ToolRequest("review", "review_history"))
    assert json.loads(response.stdout) == {"available_ids": list(range(40)), "frames": []}


def test_transition_between_plain_and_trusted_history_preserves_integrity():
    history = source(44)
    tools = ObservationTools(None)
    for count, plain in [(40, True), (41, False), (42, False), (43, True), (44, False)]:
        assert (
            tools.record(observation(history.prefix(count), plain=plain), count - 40) == count - 1
        )
