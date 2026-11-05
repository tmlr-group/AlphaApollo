# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Runtime owns episode state independently of a provider or Environment domain."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from alphaapollo.reasoning.agents.model.base import ToolCall
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.environment_episode import (
    EnvironmentEpisode,
    EnvironmentEpisodeOptions,
)
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    ENVIRONMENT_SOCKET_NAME,
    EnvironmentSocketToolBridge,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import (
    ExternalAgentRuntime,
    ExternalEvent,
    ExternalRunOutcome,
)
from alphaapollo.tool_execution.environments.base import (
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.tool_execution.tools.base import ToolSpec


class _TextEnvironment:
    """A text-only Environment with no simulator or provider dependencies."""

    def __init__(self) -> None:
        self.closed = False

    def init(self, context: object) -> EnvironmentInitResult:
        return EnvironmentInitResult(observation="Public document contents")

    def step(self, action: object) -> EnvironmentTransition:
        return EnvironmentTransition(
            observation="Document review complete",
            reward=1.0,
            done=True,
            success=True,
            termination_reason="model_output",
        )

    def close(self) -> None:
        self.closed = True


def _task(task_id: str, **kwargs: object) -> AgentTask:
    return AgentTask(task_id=task_id, system="Review a document", prompt=task_id, **kwargs)


def test_runtime_injects_fresh_episode_state_into_non_codex_sessions(tmp_path: Path) -> None:
    episodes: list[EnvironmentEpisode] = []
    options = EnvironmentEpisodeOptions(max_continuations=1, network_retries=0)

    class Session:
        episode_options = options

        def run(
            self, task: AgentTask, *, workspace: Path, episode: EnvironmentEpisode
        ) -> ExternalRunOutcome:
            assert isinstance(episode, EnvironmentEpisode)
            assert episode.workspace == workspace.resolve()
            assert episode.options == options
            assert episode.tools == task.tools
            assert episode.metadata["premature_turn_continuations"] == 0
            episodes.append(episode)
            episode.initial_content(task.prompt)
            assert episode.completed_turn() is not None
            with pytest.raises(RuntimeError):
                episode.completed_turn()
            return ExternalRunOutcome(final_text="Document reviewed")

        def close(self) -> None:
            pass

    runtime = ExternalAgentRuntime(
        Session,
        agent="document-provider",
        model="document-model",
        workspace_root=tmp_path,
        keep_workspaces=True,
    )
    tasks = [_task(name, tools=("inspect_document",)) for name in ("first", "second")]
    try:
        results = runtime.run_batch(tasks)
    finally:
        runtime.close()

    assert len(results) == len(episodes) == 2
    assert episodes[0] is not episodes[1]
    assert episodes[0].workspace != episodes[1].workspace
    for task, episode in zip(tasks, episodes, strict=True):
        index = episode.workspace / "observations/history.jsonl"
        recalls = [json.loads(line) for line in index.read_text().splitlines()]
        assert len(recalls) == 1
        assert recalls[0]["observation_index"] == 0
        observation = json.loads((episode.workspace / recalls[0]["record_path"]).read_text())
        assert observation["content"] == [{"type": "text", "text": task.prompt}]


def test_non_codex_tool_loop_continues_through_real_environment_feedback(tmp_path: Path) -> None:
    actions = []
    lifecycle = []
    delivered_feedback = []
    history = []
    workspaces = []
    continuations = []

    class DocumentEnvironment:
        def init(self, context):
            lifecycle.append("environment_init")
            return EnvironmentInitResult(observation="Inspect both document sections")

        def tool_specs(self):
            return (
                ToolSpec(
                    tool_id="inspect_document",
                    description="Inspect the next document section",
                    parameters={"type": "object", "properties": {}},
                ),
            )

        def step(self, action):
            assert action["function"]["name"] == "inspect_document"
            actions.append(action)
            assert len(actions) <= 2, "Finished document must not be inspected again"
            done = len(actions) == 2
            feedback = {
                "environment_terminated": done,
                "inspected_sections": len(actions),
                "tool": {"progress_uncertain": False},
            }
            return EnvironmentTransition(
                observation=json.dumps(feedback),
                reward=1.0 if done else 0.0,
                done=done,
                success=True if done else None,
                termination_reason="document_reviewed" if done else None,
                metadata={"tool_request": {"tool_id": "inspect_document"}},
            )

        def close(self):
            lifecycle.append("environment_close")

    class Session:
        episode_options = EnvironmentEpisodeOptions(max_continuations=1, network_retries=0)

        def run(self, task, *, workspace, episode, cancel):
            assert task.prompt == "Inspect both document sections"
            assert not cancel.is_set()
            episode.initial_content(task.prompt)
            bridge = EnvironmentSocketToolBridge(workspace / ENVIRONMENT_SOCKET_NAME)
            events = []
            try:
                assert [spec.tool_id for spec in bridge.tool_specs()] == list(task.tools)
                for index in (1, 2):
                    call = ToolCall(id=f"inspect-{index}", name="inspect_document", arguments="{}")
                    feedback = bridge.dispatch(
                        {"id": call.id, "function": {"name": call.name, "arguments": {}}},
                        None,
                    )
                    payload = feedback.observation_payload()
                    blocks = feedback.content_blocks()
                    delivered_feedback.append(list(blocks))
                    episode.record_tool_result(payload, blocks)
                    events.extend(
                        (
                            ExternalEvent(kind="tool_call", tool_call=call),
                            ExternalEvent(
                                kind="tool_result",
                                content=json.dumps(payload),
                                call_id=call.id,
                                tool_id=call.name,
                            ),
                        )
                    )
                    if episode.stop_after_tool_result():
                        assert index == 2
                        assert episode.completed_turn() is None
                        assert cancel.wait(1), "Environment termination must reach the session"
                        break
                    # The scripted model ends after its first action; only the
                    # shared policy authorizes proceeding to the second action.
                    continuation = episode.completed_turn()
                    assert continuation is not None
                    continuations.append(continuation)
                return ExternalRunOutcome(
                    final_text="", events=tuple(events), provider_metadata=episode.metadata
                )
            finally:
                bridge.close()
                with pytest.raises(RuntimeError, match="closed"):
                    bridge.tool_specs()

        def close(self):
            lifecycle.append("session_close")

    def observe_workspace(task, workspace):
        workspaces.append(workspace)
        assert not (workspace / ENVIRONMENT_SOCKET_NAME).exists()
        recalls = [
            json.loads(line)
            for line in (workspace / "observations/history.jsonl").read_text().splitlines()
        ]
        assert [record["observation_index"] for record in recalls] == [0, 1, 2]
        history.extend(
            json.loads((workspace / record["record_path"]).read_text())["content"]
            for record in recalls
        )

    runtime = ExternalAgentRuntime(
        Session,
        agent="document-provider",
        model="document-model",
        environment_factory=lambda _: DocumentEnvironment(),
        workspace_root=tmp_path,
        workspace_observe=observe_workspace,
        post_termination_grace_s=0,
    )
    try:
        result = runtime.run(_task("review", tools=("inspect_document",)))
    finally:
        runtime.close()

    assert [action["id"] for action in actions] == ["inspect-1", "inspect-2"]
    assert len(continuations) == 1 and continuations[0].delay_s == 0
    assert result.termination_reason == "document_reviewed"
    assert [turn.environment_transition.done for turn in result.turns] == [False, True]
    assert result.turns[-1].environment_transition.success is True
    assert result.metadata["external"]["premature_turn_continuations"] == 1
    assert result.metadata["external"]["network_retries"] == 0
    assert result.metadata["external"]["environment_terminated"] is True
    assert history == [
        [{"type": "text", "text": "Inspect both document sections"}],
        *delivered_feedback,
    ]
    assert [
        json.loads(json.loads(blocks[0]["text"])["content"])["inspected_sections"]
        for blocks in delivered_feedback
    ] == [1, 2]
    assert lifecycle == ["environment_init", "environment_close", "session_close"]
    assert len(workspaces) == 1 and not workspaces[0].exists()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("keep_workspaces", [False, True])
@pytest.mark.parametrize("session_fails", [False, True])
def test_episode_history_uses_runtime_cleanup_and_public_environment_input(
    tmp_path: Path, keep_workspaces: bool, session_fails: bool
) -> None:
    workspaces: list[Path] = []
    environments: list[_TextEnvironment] = []
    closed: list[bool] = []

    class Session:
        episode_options = EnvironmentEpisodeOptions()

        def run(
            self,
            task: AgentTask,
            *,
            workspace: Path,
            episode: EnvironmentEpisode,
            cancel: threading.Event,
        ) -> ExternalRunOutcome:
            assert isinstance(cancel, threading.Event)
            assert not cancel.is_set()
            assert task.task_payload == {}
            assert task.prompt == "Public document contents"
            assert episode.completed_turn() is None  # Read-only stages may finish normally.
            workspaces.append(workspace)
            episode.initial_content(task.prompt)
            stored = (workspace / "observations/000000/observation.json").read_text()
            assert "Public document contents" in stored
            assert "PRIVATE-EVALUATION-CANARY" not in stored
            if session_fails:
                raise RuntimeError("provider failed after recording public input")
            return ExternalRunOutcome(final_text="Document reviewed")

        def close(self) -> None:
            closed.append(True)

    def environment_factory(task: AgentTask) -> _TextEnvironment:
        assert task.task_payload == {"answer": "PRIVATE-EVALUATION-CANARY"}
        environment = _TextEnvironment()
        environments.append(environment)
        return environment

    runtime = ExternalAgentRuntime(
        Session,
        agent="document-provider",
        model="document-model",
        workspace_root=tmp_path,
        keep_workspaces=keep_workspaces,
        environment_factory=environment_factory,
    )
    task = _task("review", task_payload={"answer": "PRIVATE-EVALUATION-CANARY"})
    try:
        if session_fails:
            with pytest.raises(RuntimeError, match="provider failed"):
                runtime.run(task)
        else:
            runtime.run(task)
    finally:
        runtime.close()

    assert closed == [True]
    assert len(environments) == 1 and environments[0].closed
    assert len(workspaces) == 1
    assert (workspaces[0] / "observations/history.jsonl").exists() is keep_workspaces
    assert workspaces[0].exists() is keep_workspaces


@pytest.mark.parametrize("with_environment", [False, True])
def test_legacy_session_keeps_workspace_only_call_contract(
    tmp_path: Path, with_environment: bool
) -> None:
    calls: list[Path] = []

    class Session:
        def run(self, task: AgentTask, *, workspace: Path) -> ExternalRunOutcome:
            calls.append(workspace)
            return ExternalRunOutcome(final_text="Document reviewed")

        def close(self) -> None:
            pass

    runtime = ExternalAgentRuntime(
        Session,
        agent="legacy-provider",
        model="document-model",
        workspace_root=tmp_path,
        environment_factory=(lambda _: _TextEnvironment()) if with_environment else None,
    )
    try:
        runtime.run(_task("review"))
    finally:
        runtime.close()
    assert len(calls) == 1
    assert not calls[0].exists()


@pytest.mark.parametrize("with_environment", [False, True])
def test_keyword_capable_session_does_not_implicitly_opt_into_episode_policy(
    tmp_path: Path, with_environment: bool
) -> None:
    received: list[dict[str, object]] = []

    class Session:
        def run(self, task: AgentTask, *, workspace: Path, **kwargs: object) -> ExternalRunOutcome:
            received.append(kwargs)
            assert not (workspace / "observations").exists()
            return ExternalRunOutcome(final_text="Document reviewed")

        def close(self) -> None:
            pass

    runtime = ExternalAgentRuntime(
        Session,
        agent="plain-provider",
        model="document-model",
        workspace_root=tmp_path,
        environment_factory=(lambda _: _TextEnvironment()) if with_environment else None,
    )
    try:
        runtime.run(_task("review"))
    finally:
        runtime.close()

    assert len(received) == 1
    if with_environment:
        assert set(received[0]) == {"cancel"}
        assert isinstance(received[0]["cancel"], threading.Event)
    else:
        assert received == [{}]


@pytest.mark.parametrize("keep_workspaces", [False, True])
def test_auxiliary_calls_receive_isolated_read_only_episode_state(
    tmp_path: Path, keep_workspaces: bool
) -> None:
    episodes: list[EnvironmentEpisode] = []
    closed: list[bool] = []

    class Session:
        episode_options = EnvironmentEpisodeOptions(max_continuations=0, network_retries=1)

        def run(
            self, task: AgentTask, *, workspace: Path, episode: EnvironmentEpisode
        ) -> ExternalRunOutcome:
            assert episode.workspace == workspace.resolve()
            assert task.tools == episode.tools == ()
            assert episode.metadata == {"network_retries": 0, "premature_turn_continuations": 0}
            episodes.append(episode)
            episode.initial_content(task.prompt)
            assert episode.failed_turn("temporary disconnect", retryable=True) is not None
            assert episode.completed_turn() is None
            return ExternalRunOutcome(final_text="Review the citations first")

        def close(self) -> None:
            closed.append(True)

    def forbidden_environment(task: AgentTask) -> None:
        pytest.fail("Auxiliary planning must not initialize a candidate Environment")

    runtime = ExternalAgentRuntime(
        Session,
        agent="document-provider",
        model="document-model",
        workspace_root=tmp_path,
        keep_workspaces=keep_workspaces,
        environment_factory=forbidden_environment,
    )
    try:
        for prompt in ("First plan", "Revised plan"):
            result = runtime.generate_auxiliary(
                request_id="same-request", system="Plan a document review", prompt=prompt
            )
            assert result.content == "Review the citations first"
    finally:
        runtime.close()

    assert closed == [True, True]
    assert len(episodes) == 2 and episodes[0] is not episodes[1]
    assert episodes[0].workspace != episodes[1].workspace
    for episode, prompt in zip(episodes, ("First plan", "Revised plan"), strict=True):
        index = episode.workspace / "observations/history.jsonl"
        assert index.exists() is keep_workspaces
        if keep_workspaces:
            recalls = [json.loads(line) for line in index.read_text().splitlines()]
            assert len(recalls) == 1
            record = json.loads((episode.workspace / recalls[0]["record_path"]).read_text())
            assert record["content"] == [
                {"type": "text", "text": f"Plan a document review\n\n{prompt}"}
            ]


@pytest.mark.parametrize("signature", ["positional_only", "variadic_positional", "unavailable"])
def test_episode_options_without_keyword_support_preserve_legacy_invocation(
    tmp_path: Path, signature: str
) -> None:
    calls = []

    def positional_only(self, task, episode=None, /, *, workspace):
        assert episode is None
        calls.append(task.task_id)
        return ExternalRunOutcome(final_text="Document reviewed")

    def variadic_positional(self, task, *episode, workspace):
        assert episode == ()
        calls.append(task.task_id)
        return ExternalRunOutcome(final_text="Document reviewed")

    def unavailable(self, task, *, workspace):
        calls.append(task.task_id)
        return ExternalRunOutcome(final_text="Document reviewed")

    unavailable.__signature__ = object()

    class Session:
        episode_options = EnvironmentEpisodeOptions()
        run = {
            "positional_only": positional_only,
            "variadic_positional": variadic_positional,
            "unavailable": unavailable,
        }[signature]

        def close(self):
            pass

    runtime = ExternalAgentRuntime(
        Session, agent="legacy-provider", model="document-model", workspace_root=tmp_path
    )
    try:
        result = runtime.run(_task("review"))
    finally:
        runtime.close()
    assert result.final_text == "Document reviewed"
    assert calls == ["review"]


def test_session_type_error_is_propagated_without_repeating_the_invocation(tmp_path: Path) -> None:
    calls = []
    closed = []
    failure = TypeError("provider failed after an action")

    class Session:
        episode_options = EnvironmentEpisodeOptions()

        def run(self, task, *, workspace, episode):
            assert isinstance(episode, EnvironmentEpisode)
            calls.append(task.task_id)
            raise failure

        def close(self):
            closed.append(True)

    runtime = ExternalAgentRuntime(
        Session, agent="document-provider", model="document-model", workspace_root=tmp_path
    )
    try:
        with pytest.raises(TypeError) as caught:
            runtime.run(_task("review"))
    finally:
        runtime.close()
    assert caught.value is failure
    assert calls == ["review"]
    assert closed == [True]
