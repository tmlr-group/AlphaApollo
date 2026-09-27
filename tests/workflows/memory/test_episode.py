"""Memory for the robotics evaluation route: gating, recall, and projection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.common.environment.base import EnvironmentTransition
from alphaapollo.evolving.memory import MemoryBackendRegistry, WorkingMemory
from alphaapollo.reasoning.runtime import AgentResult, AgentTurn
from alphaapollo.workflows.config import (
    ConfigError,
    MemoryConfig,
    evaluation_profile_digest,
    parse_run_config,
)
from alphaapollo.workflows.memory import WORKFLOW_MEMORY_HEADER, WorkflowMemorySession
from alphaapollo.workflows.memory.episode import (
    RoboticsEpisodeMemory,
    build_robotics_episode_memory,
)
from tests.workflows.test_robotics_evaluation import _raw_config


def _agent_config(tmp_path: Path, **memory: object) -> dict[str, object]:
    raw = _raw_config(tmp_path)
    raw["runtimes"] = {"robot_agent": {"type": "fake"}}
    raw["deployment"] = {"type": "fake", "options": {}}
    raw["driver"] = {
        "type": "agent",
        "options": {"runtime": "robot_agent", "system_prompt": "drive the robot"},
    }
    if memory:
        raw["memory"] = dict(memory)
    return raw


def _terminal_result(task_id: str = "row-0-0") -> AgentResult:
    return AgentResult(
        task_id=f"{task_id}:episode",
        final_text="the bowl stayed on the table",
        metadata={"environment_init": {"benchmark": "libero"}},
        turns=(
            AgentTurn(
                index=0,
                generation_request=object(),
                generation_response=object(),
                environment_transition=EnvironmentTransition(
                    observation={"environment_success": False},
                    reward=0.0,
                    done=True,
                    success=False,
                    termination_reason="policy_horizon_exhausted",
                    metadata={"event_id": "row-0-0:episode", "turns_used": 4},
                ),
            ),
        ),
    )


@pytest.mark.parametrize("existing_journal", [False, True])
def test_evaluation_without_memory_builds_no_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing_journal: bool
) -> None:
    """No memory block means no session or journal recovery, even with old output."""
    from alphaapollo.workflows.memory import episode as episode_module

    config = parse_run_config(_agent_config(tmp_path), base_dir=tmp_path)
    journal = tmp_path / "workflow-memory.jsonl"
    stale = b"an unrelated, unreadable previous journal\n\xe4"
    if existing_journal:
        journal.write_bytes(stale)

    def unexpected_session(*args, **kwargs):
        pytest.fail("memory-off evaluation must not construct or recover a session")

    monkeypatch.setattr(episode_module, "WorkflowMemorySession", unexpected_session)
    assert config.memory is None
    assert build_robotics_episode_memory(config, root=tmp_path) is None
    if existing_journal:
        assert journal.read_bytes() == stale
    else:
        assert not journal.exists()


def test_memory_requires_the_agent_driver(tmp_path: Path) -> None:
    """Under a driver with no agent prompt the block would do nothing."""

    raw = _raw_config(tmp_path)
    raw["memory"] = {"adapter": "robotics", "profile": "full"}

    with pytest.raises(ConfigError, match="driver.type='agent'"):
        parse_run_config(raw, base_dir=tmp_path)


def test_memory_is_refused_under_formal_scope(tmp_path: Path) -> None:
    """Formal scores sample rollouts as independent repetitions."""

    raw = _agent_config(tmp_path, adapter="robotics", profile="full")
    execution = raw["execution"]
    assert isinstance(execution, dict)
    execution["scope"] = "formal"

    with pytest.raises(ConfigError, match="scope='diagnostic'"):
        parse_run_config(raw, base_dir=tmp_path)


def test_configured_memory_builds_a_session_scoped_to_the_profile(tmp_path: Path) -> None:
    config = parse_run_config(
        _agent_config(tmp_path, adapter="robotics", profile="full"),
        base_dir=tmp_path,
    )

    memory = build_robotics_episode_memory(config)

    assert isinstance(memory, RoboticsEpisodeMemory)
    assert config.evaluation_profile is not None
    # The namespace carries the full benchmark semantics, not just the id: two
    # custom profiles may share an id while differing in what they measure.
    assert memory._session.workflow_name == (
        f"evaluation:{config.evaluation_profile.profile_id}"
        f":{evaluation_profile_digest(config.evaluation_profile)}"
    )
    assert memory._session.run_id == "test-run"
    assert memory._session.journal_path == config.output.directory / "workflow-memory.jsonl"


def test_episode_outcome_is_recalled_by_the_next_episode(tmp_path: Path) -> None:
    """The evidence one attempt leaves is what the next attempt receives."""

    session = WorkflowMemorySession(
        MemoryConfig(adapter="robotics", profile="full"),
        workflow_name="evaluation:profile-v1",
        run_id="run-1",
        journal_path=tmp_path / "workflow-memory.jsonl",
    )
    memory = RoboticsEpisodeMemory(session)

    # The full profile always renders the branch scratchpad block, so a
    # first episode gets context without any recalled evidence in it.
    first = memory.recall(task_key="row-0-0", instruction="place the bowl", episode_id="e-0")
    assert WORKFLOW_MEMORY_HEADER not in first

    memory.stage(
        task_key="row-0-0",
        instruction="place the bowl",
        episode_id="e-0",
        result=_terminal_result(),
    )
    memory.settle(episode_id="e-0", accepted=True)
    recalled = memory.recall(task_key="row-0-0", instruction="place the bowl", episode_id="e-1")

    assert WORKFLOW_MEMORY_HEADER in recalled
    assert '"success":false' in recalled
    assert '"termination_reason":"policy_horizon_exhausted"' in recalled
    assert '"agent_summary_trust":"untrusted"' in recalled
    events = [
        json.loads(line)
        for line in (tmp_path / "workflow-memory.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    committed = [event["entry_id"] for event in events if event["kind"] == "write_committed"]
    retrieved = [event for event in events if event["kind"] == "memory_retrieve"]
    assert committed and retrieved
    assert retrieved[-1]["entry_ids"] == committed


def test_a_different_task_recalls_nothing(tmp_path: Path) -> None:
    session = WorkflowMemorySession(
        MemoryConfig(adapter="robotics", profile="full"),
        workflow_name="evaluation:profile-v1",
        run_id="run-1",
        journal_path=tmp_path / "workflow-memory.jsonl",
    )
    memory = RoboticsEpisodeMemory(session)
    memory.stage(
        task_key="row-0-0",
        instruction="place the bowl",
        episode_id="e-0",
        result=_terminal_result(),
    )
    memory.settle(episode_id="e-0", accepted=True)

    other = memory.recall(task_key="row-1-0", instruction="open the drawer", episode_id="e-0")

    assert WORKFLOW_MEMORY_HEADER not in other


def _cross_run_episode_memory(
    run_id: str,
    store: WorkingMemory,
    tmp_path: Path,
) -> RoboticsEpisodeMemory:
    """One episode memory per run, over one shared persistent store."""

    registry = MemoryBackendRegistry()
    registry.register("example-framework", lambda config: store)
    return RoboticsEpisodeMemory(
        WorkflowMemorySession(
            MemoryConfig(
                adapter="robotics",
                profile="full",
                mode="persistent",
                cross_run=True,
                persistent_backend="example-framework",
                persistent_config={},
            ),
            workflow_name="evaluation:profile-v1",
            # The evaluation route refuses to reuse an output directory, so a
            # second invocation necessarily writes a fresh journal: nothing can
            # cross through recovery, only through the persistent channel.
            journal_path=tmp_path / f"workflow-memory-{run_id}.jsonl",
            run_id=run_id,
            backends=registry,
        )
    )


def test_cross_run_episode_outcome_reaches_the_next_run(tmp_path: Path) -> None:
    """#340 through this route: run B starts with run A's episode evidence."""

    store = WorkingMemory()

    first = _cross_run_episode_memory("run-1", store, tmp_path)
    first.stage(
        task_key="libero_object:0:place_the_bowl",
        instruction="place the bowl",
        episode_id="e-0",
        result=_terminal_result(),
    )
    first.settle(episode_id="e-0", accepted=True)

    second = _cross_run_episode_memory("run-2", store, tmp_path)
    recalled = second.recall(
        task_key="libero_object:0:place_the_bowl",
        instruction="place the bowl",
        episode_id="e-0",
    )

    assert WORKFLOW_MEMORY_HEADER in recalled
    assert '"termination_reason":"policy_horizon_exhausted"' in recalled
    assert '"agent_summary_trust":"untrusted"' in recalled


def test_run_scoped_episode_outcome_stays_inside_its_run(tmp_path: Path) -> None:
    """Isolation regression: the default never leaks one run into another."""

    store = WorkingMemory()
    registry = MemoryBackendRegistry()
    registry.register("example-framework", lambda config: store)

    def session(run_id: str) -> RoboticsEpisodeMemory:
        return RoboticsEpisodeMemory(
            WorkflowMemorySession(
                MemoryConfig(
                    adapter="robotics",
                    profile="full",
                    mode="persistent",
                    persistent_backend="example-framework",
                    persistent_config={},
                ),
                workflow_name="evaluation:profile-v1",
                journal_path=tmp_path / f"workflow-memory-{run_id}.jsonl",
                run_id=run_id,
                backends=registry,
            )
        )

    first = session("run-1")
    first.stage(
        task_key="libero_object:0:place_the_bowl",
        instruction="place the bowl",
        episode_id="e-0",
        result=_terminal_result(),
    )
    first.settle(episode_id="e-0", accepted=True)
    recalled = session("run-2").recall(
        task_key="libero_object:0:place_the_bowl",
        instruction="place the bowl",
        episode_id="e-0",
    )

    assert WORKFLOW_MEMORY_HEADER not in recalled


def test_cross_run_requires_persistent_mode_in_a_recipe(tmp_path: Path) -> None:
    """A persistent lifetime in a process-local store is a silent no-op."""

    with pytest.raises(ConfigError, match="cross_run"):
        parse_run_config(
            _agent_config(tmp_path, adapter="robotics", profile="full", cross_run=True),
            base_dir=tmp_path,
        )


def test_memory_faults_never_fail_the_episode(tmp_path: Path) -> None:
    """An evaluated episode is the evaluator's to score; memory is best effort."""

    class ExplodingSession(WorkflowMemorySession):
        def render_context(self, *args: object, **kwargs: object) -> str:
            raise RuntimeError("backend down")

        def observe_output(self, *args: object, **kwargs: object) -> str | None:
            raise RuntimeError("backend down")

    memory = RoboticsEpisodeMemory(
        ExplodingSession(
            MemoryConfig(adapter="robotics", profile="full"),
            workflow_name="evaluation:profile-v1",
            run_id="run-1",
            journal_path=tmp_path / "workflow-memory.jsonl",
        )
    )

    # A failing session yields no context at all rather than propagating.
    assert memory.recall(task_key="row-0-0", instruction="place the bowl", episode_id="e-0") == ""
    memory.stage(
        task_key="row-0-0",
        instruction="place the bowl",
        episode_id="e-0",
        result=_terminal_result(),
    )
    memory.settle(episode_id="e-0", accepted=True)


def test_memory_refuses_the_verification_adapter_on_this_route(tmp_path: Path) -> None:
    """The default adapter projects nothing here, so it must not compose.

    `adapter` defaults to 'verification', which projects verifier verdicts and
    returns None for this route's terminal AgentResult. Accepted silently, a
    block like `memory: {mode: working}` would run and store nothing.
    """

    with pytest.raises(ConfigError, match="memory.adapter='robotics'"):
        parse_run_config(_agent_config(tmp_path, mode="working", top_k=3), base_dir=tmp_path)

    with pytest.raises(ConfigError, match="memory.adapter='robotics'"):
        parse_run_config(_agent_config(tmp_path, adapter="verification"), base_dir=tmp_path)


def test_unified_adapter_is_accepted_on_this_route(tmp_path: Path) -> None:
    config = parse_run_config(
        _agent_config(tmp_path, adapter="unified", profile="full"),
        base_dir=tmp_path,
    )

    assert build_robotics_episode_memory(config) is not None


def test_journal_follows_the_resolved_run_root(tmp_path: Path) -> None:
    """A workdir override moves the run; the journal has to move with it.

    `run_robotics_evaluation` resolves its root from `workdir` when one is
    given. Left on `output.directory`, memory would be recovered from and
    written to a directory holding no Episodes of this run -- and a stale
    journal there carrying the same run_id would be replayed into it.
    """

    config = parse_run_config(
        _agent_config(tmp_path, adapter="robotics", profile="full"),
        base_dir=tmp_path,
    )
    workdir = tmp_path / "elsewhere"

    memory = build_robotics_episode_memory(config, root=workdir)

    assert memory is not None
    assert memory._session.journal_path == workdir / "workflow-memory.jsonl"
    # Absent an override the configured output directory still wins.
    default = build_robotics_episode_memory(config)
    assert default is not None
    assert default._session.journal_path == config.output.directory / "workflow-memory.jsonl"


def _staging_memory(tmp_path: Path) -> RoboticsEpisodeMemory:
    return RoboticsEpisodeMemory(
        WorkflowMemorySession(
            MemoryConfig(adapter="robotics", profile="full"),
            workflow_name="evaluation:profile-v1",
            run_id="run-1",
            journal_path=tmp_path / "workflow-memory.jsonl",
        )
    )


def _committed(tmp_path: Path) -> list[str]:
    journal = tmp_path / "workflow-memory.jsonl"
    if not journal.is_file():
        return []
    return [
        json.loads(line)["entry_id"]
        for line in journal.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["kind"] == "write_committed"
    ]


def test_a_staged_episode_is_not_stored_until_the_evaluator_accepts(tmp_path: Path) -> None:
    """The runner is not the authority on whether an Episode happened."""

    memory = _staging_memory(tmp_path)

    memory.stage(
        task_key="libero_object:0:place_the_bowl",
        instruction="place the bowl",
        episode_id="e-0",
        result=_terminal_result(),
    )
    assert _committed(tmp_path) == []

    memory.settle(episode_id="e-0", accepted=True)
    assert len(_committed(tmp_path)) == 1


def test_a_rejected_episode_is_never_stored(tmp_path: Path) -> None:
    """An invalid or fatal Episode is infrastructure noise, not task evidence.

    Under cross_run a single stored one would steer every later run of the task.
    """

    memory = _staging_memory(tmp_path)
    memory.stage(
        task_key="libero_object:0:place_the_bowl",
        instruction="place the bowl",
        episode_id="e-0",
        result=_terminal_result(),
    )

    memory.settle(episode_id="e-0", accepted=False)

    assert _committed(tmp_path) == []
    # The stage is consumed, so a later settle cannot resurrect it.
    memory.settle(episode_id="e-0", accepted=True)
    assert _committed(tmp_path) == []


def test_retrying_an_invalid_episode_stores_one_entry(tmp_path: Path) -> None:
    """The evaluator retries invalid Episodes; each retry replaces the stage."""

    memory = _staging_memory(tmp_path)
    for _attempt in range(3):
        memory.stage(
            task_key="libero_object:0:place_the_bowl",
            instruction="place the bowl",
            episode_id="e-0",
            result=_terminal_result(),
        )

    memory.settle(episode_id="e-0", accepted=True)

    assert len(_committed(tmp_path)) == 1


def test_settling_an_unknown_episode_is_a_no_op(tmp_path: Path) -> None:
    """The evaluator settles every Episode, including ones with no memory."""

    memory = _staging_memory(tmp_path)

    memory.settle(episode_id="never-staged", accepted=True)

    assert _committed(tmp_path) == []


def test_memory_diagnostics_join_committed_writes_and_keep_missing_unavailable(
    tmp_path, monkeypatch
):
    from alphaapollo.workflows.config import MemoryConfig
    from alphaapollo.workflows.memory import WorkflowMemorySession
    from alphaapollo.workflows.memory.episode import (
        RoboticsEpisodeMemory,
        read_episode_memory_diagnostics,
    )
    from tests.workflows.memory.test_episode import _terminal_result

    path = tmp_path / "workflow-memory.jsonl"
    session = WorkflowMemorySession(
        MemoryConfig(adapter="robotics", profile="full"),
        workflow_name="fixture",
        run_id="run",
        journal_path=path,
    )
    memory = RoboticsEpisodeMemory(session)
    assert memory.recall(task_key="task", instruction="move", episode_id="episode")
    memory.stage(
        task_key="task", instruction="move", episode_id="episode", result=_terminal_result()
    )
    memory.settle(episode_id="episode", accepted=True)
    path.write_bytes(path.read_bytes() + b"\xe4")
    before = path.read_bytes()

    def forbid_session(*args, **kwargs):
        pytest.fail("reporting must not recover memory")

    monkeypatch.setattr("alphaapollo.workflows.memory.WorkflowMemorySession", forbid_session)
    report = read_episode_memory_diagnostics(path, run_id="run", episode_ids=["episode", "absent"])
    assert report["rejections"] == []
    assert [row["status"] for row in report["episodes"]["episode"]["events"]] == [
        "context_returned",
        "staged",
        "write_completed",
    ]
    assert report["episodes"]["absent"]["status"] == "unavailable"
    assert report["retrieval_hits"] is None
    assert path.read_bytes() == before


@pytest.mark.parametrize("tail", [b"", b"\xe4", b'{"incomplete":'])
def test_memory_unconfirmed_write_is_preserved_and_reporting_is_read_only(tmp_path, tail):
    from alphaapollo.workflows.memory.episode import read_episode_memory_diagnostics

    path = tmp_path / "journal.jsonl"
    event = {
        "version": 1,
        "run_id": "run",
        "sequence": 1,
        "kind": "robotics_episode_memory",
        "episode_id": "episode",
        "operation": "settle",
        "status": "write_unconfirmed",
        "entry_id": None,
    }
    content = json.dumps(event).encode() + b"\n" + tail
    path.write_bytes(content)
    report = read_episode_memory_diagnostics(path, run_id="run", episode_ids=["episode"])
    assert report["status"] == "partial"
    assert report["episodes"]["episode"]["events"][0]["status"] == "write_unconfirmed"
    assert path.read_bytes() == content
    path.write_bytes(content + b"\nmalformed\n")
    report = read_episode_memory_diagnostics(path, run_id="run", episode_ids=["episode"])
    assert report["status"] == "unavailable"
    assert report["rejections"]
