"""Controlled context admission and explicit memory; no live model is required."""

import copy
import json
import time
from types import SimpleNamespace

import pytest

from alphaapollo.task_service.conversations.context import (
    DEFAULTS,
    ContextGuard,
    packet,
    settings,
    snapshot,
    validate_snapshot,
)
from alphaapollo.task_service.conversations.notes import ProjectNotes
from alphaapollo.task_service.conversations.views import context_projection
from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.storage import atomic_json, read_json
from alphaapollo.task_service.tasks.control import TaskControl
from alphaapollo.task_service.tasks.recovery import digest
from alphaapollo.tool_execution.control import StopRequested
from alphaapollo.workflows import WorkflowInput, run_workflow
from alphaapollo.workflows.config import parse_run_config

from .test_conversations import conversation as conversation_fixture
from .test_recovery import boundary as boundary_fixture

conversation = conversation_fixture
boundary = boundary_fixture


@pytest.mark.parametrize("branch", [False, True])
@pytest.mark.parametrize("pin_kind", ["source", "context"])
@pytest.mark.parametrize("mutation", ["trajectory", "status"])
def test_context_rejects_changed_previously_pinned_ancestor(
    conversation, monkeypatch, branch, pin_kind, mutation
):
    from alphaapollo.task_service.conversations.history import completed_history

    store, raw, _ = conversation
    store.mutate("a", "context", {**DEFAULTS, "enabled": True})
    identity = "b" if branch else "a"
    if branch:
        store.mutate("a", "branch", {"id": "b", "task_id": "first", "title": "B"})
    saved = completed_history(store.service.state / "first")
    folder = store.service.state / "child"
    folder.mkdir()
    recipe = copy.deepcopy(raw)
    recipe["output"]["directory"] = str(folder / "run")
    control = TaskControl(folder, time.monotonic() + 30)
    control.history = saved["messages"]
    prompt = "Repeat the release token"
    run_workflow(
        parse_run_config(recipe), inputs=[WorkflowInput("child", prompt)], execution_control=control
    )
    ancestry = copy.deepcopy(store.service.jobs["first"]["ancestry"])
    pin = {"task_id": "first", "sha256": saved["sha256"]}
    ancestry.update(conversation_id=identity, message_id="child-message", parent_id="first")
    ancestry[pin_kind] = pin if pin_kind == "source" else {"sources": [pin]}
    job = copy.deepcopy(store.service.jobs["first"])
    job.update(id="child", prompt=prompt, title=prompt, ancestry=ancestry)
    atomic_json(folder / "task.json", job)
    atomic_json(
        folder / "request.json", {"recipe": recipe, "prompt": prompt, "conversation": ancestry}
    )
    store.service.jobs["child"] = job
    record = store.read(identity)
    record["inputs"].append(
        {
            "id": "child-message",
            "prompt": prompt,
            "mode": "followup",
            "head": "first",
            "state": "queued",
        }
    )
    store.save(record)
    store.mutate(
        identity,
        "input",
        {"id": "next", "prompt": "Repeat again", "mode": "followup", "head": "child"},
    )
    submitted = []
    monkeypatch.setattr(store.service, "submit", lambda request, **kwargs: submitted.append(kwargs))
    store.mutate(identity, "apply", {"id": "next"})
    assert len(submitted) == 1
    path = store.service.state / (
        "first/run/trajectories.jsonl" if mutation == "trajectory" else "first/task.json"
    )
    data = json.loads(path.read_text())
    if mutation == "trajectory":
        data["metadata"]["changed_after_branch"] = True
    else:
        data["status"] = "interrupted"
    path.write_text(json.dumps(data) + "\n")
    with pytest.raises(RequestError):
        store.mutate(identity, "apply", {"id": "next"})
    assert len(submitted) == 1


def test_explicit_notes_scope_exclusion_and_removal(tmp_path):
    notes = ProjectNotes(tmp_path)
    key = notes.save("a", "branch-a", "Synthetic project token: CEDAR-7351")
    assert not notes.read("b")
    assert notes.selected("a", [key])[0]["entry"]["kind"] == "claim"
    assert notes.selected("a", []) == []
    with pytest.raises(ValueError, match="missing"):
        notes.selected("b", [key])
    notes.remove("a", key)
    with pytest.raises(ValueError, match="missing"):
        notes.selected("a", [key])
    assert not notes.read("a")


def test_malformed_optional_memory_is_actionable(tmp_path):
    notes = ProjectNotes(tmp_path)
    atomic_json(notes.root / (digest("a") + ".json"), {"version": 1, "entries": []})
    with pytest.raises(ValueError, match="unreadable"):
        notes.read("a")


def test_disabling_cannot_reimport_prior_memory_injection(conversation):
    store, _, _ = conversation
    store.service.jobs["first"]["ancestry"]["context"] = {"sha256": "synthetic"}
    with pytest.raises(RequestError, match="Start a new conversation"):
        store.mutate("a", "context", DEFAULTS)


def test_context_display_redacts_captures_and_omits_unregistered_fields():
    result = context_projection(
        {
            "summary": "api_key=CONTEXT_SECRET_CANARY",
            "private": "CANARY",
            "summary_cost": {"token_usage": None},
        }
    )
    assert "CONTEXT_SECRET_CANARY" not in str(result)
    assert "private" not in result
    assert result["summary_cost"]["token_usage"] is None


@pytest.mark.parametrize(
    "update",
    [
        {"budget_tokens": 2049},
        {"budget_tokens": True},
        {"constraints": "x" * 601},
        {"memory_ids": ["bad"]},
        {"enabled": "yes"},
        {"authorization": "all"},
    ],
)
def test_invalid_settings_rejected(update):
    with pytest.raises(ValueError):
        settings({**DEFAULTS, **update}, 2048)


def test_branch_constraints_and_project_note_selection_are_independent(conversation):
    store, _, _ = conversation
    chosen = {**DEFAULTS, "enabled": True, "constraints": "Reply in English. Cite paths."}
    store.mutate("a", "context", chosen)
    store.mutate("a", "branch", {"id": "b", "task_id": "first", "title": "B"})
    store.mutate("b", "context", {**chosen, "constraints": "Reply in Spanish."})
    assert store.read("a")["context"] == chosen
    assert store.read("b")["context"]["constraints"] == "Reply in Spanish."


def test_canonical_snapshot_not_prior_injected_prefix(conversation):
    store, _, _ = conversation
    config = {**DEFAULTS, "enabled": True, "constraints": "English only. Cite paths."}
    path = store.service.state / "first/run/trajectories.jsonl"
    before = path.read_bytes()
    plan = snapshot(store.service.state, ["first"], config, [])
    validate_snapshot(store.service.state, plan)
    summary = packet(plan, True)
    assert "CEDAR-7351" in summary and "Assistant claim" in summary
    assert "English only. Cite paths." in summary
    assert plan["summary_cost"] == {"model_requests": 0, "token_usage": None}
    assert path.read_bytes() == before
    assert [m["role"] for m in plan["messages"]] == ["user", "assistant", "tool", "assistant"]
    altered = copy.deepcopy(plan)
    altered["settings"]["constraints"] = "Lost constraint"
    with pytest.raises(ValueError, match="digest"):
        validate_snapshot(store.service.state, altered)


def test_compaction_uses_visible_tool_text_and_does_not_reinject_memory(conversation):
    store, _, _ = conversation
    path = store.service.state / "first/run/trajectories.jsonl"
    data = json.loads(path.read_text())
    data["turns"][0]["environment_transition"]["metadata"]["tool_response"]["stdout"] = (
        "api_key=RAW_CANARY"
    )
    for turn in data["turns"]:
        turn["generation_request"]["messages"].insert(
            1, {"role": "user", "content": "OLD_MEMORY_INJECTION"}
        )
    path.write_text(json.dumps(data) + "\n")
    plan = snapshot(store.service.state, ["first"], {**DEFAULTS, "enabled": True}, [])
    assert "RAW_CANARY" not in packet(plan, True)
    assert "OLD_MEMORY_INJECTION" not in json.dumps(plan)
    assert "CEDAR-7351" in packet(plan, True)


class Meter:
    def __init__(self, counts):
        self.counts = iter(counts)
        self.requests = []

    def count(self, messages, tools, sampling, options):
        self.requests.append((messages, tools))
        return next(self.counts)


def guard(tmp_path, counts):
    plan = snapshot(tmp_path, [], {**DEFAULTS, "enabled": True, "budget_tokens": 512}, [])
    return ContextGuard(tmp_path, plan, {}, Meter(counts))


def test_exact_limit_and_subsequent_tool_growth(tmp_path):
    control = guard(tmp_path, [352, 353])
    messages = [{"role": "system", "content": "Policy"}, {"role": "user", "content": "Goal"}]
    candidate = control.prepare(messages, ["schema"], SimpleNamespace(max_tokens=128))
    assert candidate == messages
    with pytest.raises(ValueError, match="budget exhausted"):
        control.prepare(
            [*candidate, {"role": "tool", "content": "new result"}],
            ["schema"],
            SimpleNamespace(max_tokens=128),
        )
    report = read_json(tmp_path, "context.json")
    assert [r["status"] for r in report["requests"]] == ["admitted", "rejected"]
    assert report["requests"][0]["messages_sha256"] == digest(candidate)


def test_compaction_count_and_unavailable_accounting(tmp_path):
    control = guard(tmp_path, [400, 300])
    control.prepare([{"role": "user", "content": "Goal"}], [], SimpleNamespace(max_tokens=128))
    assert control.report["requests"][0]["compacted"] is True
    unavailable = guard(tmp_path, [])
    with pytest.raises(ValueError, match="No generation dispatched"):
        unavailable.prepare(
            [{"role": "user", "content": "Goal"}], [], SimpleNamespace(max_tokens=128)
        )
    assert unavailable.report["requests"][0]["input_tokens"] is None


def test_stop_during_context_preparation_never_dispatches(boundary):
    folder, raw, _, observed = boundary
    target = folder.parent / "count-stop"
    target.mkdir()
    raw["output"]["directory"] = str(target / "run")
    control = TaskControl(target, time.monotonic() + 30)

    class StopCounter:
        def prepare(self, messages, *args, **kwargs):
            control.cancel()
            return messages

    control.context = StopCounter()
    before = len(observed)
    with pytest.raises(StopRequested):
        run_workflow(
            parse_run_config(raw),
            inputs=[WorkflowInput("count-stop", "Read notes.txt")],
            execution_control=control,
        )
    assert len(observed) == before
