"""Explicit upgrade/relocation grants never broaden model or tool policy."""

import copy
import shutil

import pytest

from alphaapollo.task_service.conversations.context import DEFAULTS, snapshot, validate_snapshot
from alphaapollo.task_service.conversations.history import completed_history, validate_history
from alphaapollo.task_service.conversations.transitions import make_setup, validate_setup
from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.storage import atomic_json, read_json
from alphaapollo.task_service.tasks.recovery import digest

from .test_conversations import conversation as conversation_fixture
from .test_recovery import boundary as boundary_fixture

conversation = conversation_fixture
boundary = boundary_fixture


def test_explicit_relocation_preserves_old_bytes_and_exact_history(conversation, tmp_path):
    store, raw, _ = conversation
    folder = store.service.state / "first"
    original = (folder / "request.json").read_bytes()
    history = completed_history(folder)
    source = {key: history[key] for key in ("task_id", "sha256")}
    options = raw["environment"]["options"]
    shutil.copytree(options["workspace_root"], tmp_path / "moved-workspace")
    options["workspace_root"] = str(tmp_path / "moved-workspace")
    with pytest.raises(ValueError, match="current setup"):
        validate_history(store.service.state, source, raw)
    store.mutate("a", "use-current-setup", {"head": "first"})
    transition = store.read("a")["setup_transition"]
    assert (
        validate_history(store.service.state, source, raw, setup_transition=transition)
        == history["messages"]
    )
    assert (folder / "request.json").read_bytes() == original
    assert store.service.worker is None
    assert transition["from_binding"] != transition["to_binding"]
    # Accepting a setup does not authorize future changes or another boundary.
    with pytest.raises(ValueError):
        validate_setup(store.service.state, transition, {**source, "sha256": "changed"}, raw)
    other = copy.deepcopy(raw)
    other["runtimes"]["solver"]["options"]["sampling"]["max_tokens"] = 127
    with pytest.raises(ValueError):
        validate_setup(store.service.state, transition, source, other)


@pytest.mark.parametrize("field", ["model", "sampling", "policy", "files"])
def test_setup_rejects_semantic_changes(conversation, field):
    store, raw, _ = conversation
    candidate = copy.deepcopy(raw)
    if field == "model":
        candidate["runtimes"]["solver"]["options"]["model"] = "another-model"
    elif field == "sampling":
        candidate["runtimes"]["solver"]["options"]["sampling"]["max_tokens"] = 127
    elif field == "policy":
        candidate["workflow"]["roles"][0]["system_prompt"] += " Changed policy."
    else:
        candidate["environment"]["options"]["files"] = {}
    history = completed_history(store.service.state / "first")
    with pytest.raises(ValueError):
        make_setup(store.service.state, {k: history[k] for k in ("task_id", "sha256")}, candidate)


def test_setup_stale_head_pending_input_and_pinned_request_refused(conversation):
    store, raw, _ = conversation
    with pytest.raises(RequestError, match="latest"):
        store.mutate("a", "use-current-setup", {"head": "stale"})
    store.mutate("a", "use-current-setup", {"head": "first"})
    transition = store.read("a")["setup_transition"]
    folder = store.service.state / "first"
    old = read_json(folder, "request.json")
    old["untrusted_addition"] = "changed after acceptance"
    atomic_json(folder / "request.json", old)
    with pytest.raises(ValueError, match="pinned evidence"):
        validate_setup(store.service.state, transition, transition["source"], raw)
    store.mutate(
        "a",
        "input",
        {"id": "pending", "prompt": "Public follow-up", "mode": "followup", "head": "first"},
    )
    with pytest.raises(RequestError, match="held input"):
        store.mutate("a", "use-current-setup", {"head": "first"})


def test_context_pins_requests_and_legacy_records_remain_readable(conversation):
    store, _, _ = conversation
    plan = snapshot(store.service.state, ["first"], {**DEFAULTS, "enabled": True}, [])
    validate_snapshot(store.service.state, plan)
    legacy = copy.deepcopy(plan)
    legacy["sources"][0].pop("request_sha256")
    legacy["sha256"] = digest({k: v for k, v in legacy.items() if k != "sha256"})
    validate_snapshot(store.service.state, legacy)
    folder = store.service.state / "first"
    old = read_json(folder, "request.json")
    old["additional"] = "changed"
    atomic_json(folder / "request.json", old)
    with pytest.raises(ValueError, match="request changed"):
        validate_snapshot(store.service.state, plan)
    with pytest.raises(ValueError, match="request changed"):
        snapshot(store.service.state, ["first"], DEFAULTS, [], pins=plan["sources"])
