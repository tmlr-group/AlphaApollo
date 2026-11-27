"""Workflow memory for the robotics evaluation route.

An episode, rather than an individual Workflow stage, is the learning unit.
The controller's persisted verdict for attempt *n* is the evidence attempt
*n+1* can recall. This module owns the session lifetime and Workflow-side value
types, and hands Reasoning a small ``EpisodeMemory`` implementation. Both
evaluation routes project the controller outcome. Read-only diagnostics interpret
the same journal without constructing a session or recovering writes. Explicit low-level callers
of ``settle`` can still project a staged AgentResult.
"""

from __future__ import annotations

import logging
from pathlib import Path

from alphaapollo.domains.robotics.planning.controller import EpisodeResult
from alphaapollo.records.workflow.models import WorkflowInput
from alphaapollo.workflows.config import ConfigError, MemoryConfig
from alphaapollo.workflows.memory import WorkflowMemorySession
from alphaapollo.workflows.memory._journal import JournalDecodeError, read_journal_records
from alphaapollo.workflows.setup.robotics.config import RoboticsRunConfig, evaluation_profile_digest

logger = logging.getLogger(__name__)

# Every rollout of one task shares this branch so a later attempt recalls an
# earlier one. Rollouts are the repetitions memory is meant to carry evidence
# between; formal scoring needs them independent, which is why enabling memory
# under formal scope is refused outright.
#
# Under ``memory.cross_run`` (#340) the robotics adapter drops the branch suffix
# from the task id and writes PERSISTENT entries, so evidence also crosses
# invocations. This route needs that channel rather than journal recovery: a
# real evaluation refuses to resume and refuses a non-empty output directory, so
# a second invocation always starts from a fresh journal.
_EPISODE_BRANCH_INDEX = 0
_EPISODE_STEP_ID = "episode"


_DIAGNOSTIC_STATUSES = {
    "recall": {"context_returned", "empty_context", "failed"},
    "stage": {"staged"},
    "settle": {
        "not_staged",
        "rejected",
        "projection_skipped",
        "write_completed",
        "write_unconfirmed",
    },
}


class RoboticsEpisodeMemory:
    """Adapt one :class:`WorkflowMemorySession` to the episode loop."""

    def __init__(
        self, session: WorkflowMemorySession, *, controller_outcomes: bool = False
    ) -> None:
        if not isinstance(session, WorkflowMemorySession):
            raise TypeError("session must be a WorkflowMemorySession")
        self._session = session
        self._controller_outcomes = controller_outcomes
        # episode_id -> the trajectory awaiting the evaluator's verdict.
        self._staged: dict[str, tuple[str, str, object]] = {}

    def close(self) -> None:
        self._session.close()

    def recall(self, *, task_key: str, instruction: str, episode_id: str) -> str:
        """Return the agent-facing context block for one episode."""

        try:
            context = self._session.render_context(
                WorkflowInput(input_id=task_key, problem=instruction),
                branch_index=_EPISODE_BRANCH_INDEX,
                step_id=_EPISODE_STEP_ID,
                prompt=instruction,
            )
        except Exception as error:
            # Recall is an enhancement; a memory fault must not fail an
            # episode that the evaluator can otherwise run and score.
            logger.exception("robotics episode memory recall failed; continuing without it")
            self._diagnose(
                episode_id, task_key, "recall", "failed", error_type=type(error).__name__
            )
            return ""
        # Nonempty context may contain only a scratchpad, not retrieved entries.
        self._diagnose(
            episode_id, task_key, "recall", "context_returned" if context else "empty_context"
        )
        return context

    def stage(
        self,
        *,
        task_key: str,
        instruction: str,
        episode_id: str,
        result: object,
    ) -> None:
        """Hold one finished Agent trajectory until the evaluator rules on it.

        No memory entry is written here. The runner produces a trajectory before the
        controller has judged the Episode valid and before the evaluator has
        persisted it, and an invalid Episode is retried -- so writing at this
        point would store infrastructure failures as evidence about the task,
        and store every retry of one Episode again. Replacing any earlier stage
        for the same episode is what keeps a retried Episode to one entry.
        """

        self._staged[episode_id] = (task_key, instruction, result)
        self._diagnose(episode_id, task_key, "stage", "staged")

    def settle(self, *, episode_id: str, accepted: bool) -> None:
        """Store the trajectory staged for one Episode, or drop it."""

        self._settle(episode_id=episode_id, accepted=accepted)

    def settle_result(self, *, result: EpisodeResult, accepted: bool) -> None:
        """Store one accepted controller outcome after its evidence is durable."""

        if not isinstance(result, EpisodeResult):
            raise TypeError("result must be an EpisodeResult")
        if not self._controller_outcomes:
            self.settle(episode_id=result.spec.episode_id, accepted=accepted)
            return
        self._settle(
            episode_id=result.spec.episode_id,
            accepted=accepted,
            controller_result=result,
        )

    def _settle(
        self,
        *,
        episode_id: str,
        accepted: bool,
        controller_result: EpisodeResult | None = None,
    ) -> None:
        staged = self._staged.pop(episode_id, None)
        if staged is None:
            self._diagnose(episode_id, None, "settle", "not_staged")
            return
        task_key, instruction, agent_result = staged
        if not accepted:
            self._diagnose(episode_id, task_key, "settle", "rejected")
            return
        try:
            entry_id = self._session.observe_output(
                WorkflowInput(input_id=task_key, problem=instruction),
                branch_index=_EPISODE_BRANCH_INDEX,
                step_id=_EPISODE_STEP_ID,
                output=controller_result if controller_result is not None else agent_result,
            )
        except Exception as error:
            # The backend may already have stored the entry, or the commit
            # journal append may have failed. This is not a rollback claim.
            logger.exception("robotics episode memory write failed; episode result preserved")
            self._diagnose(
                episode_id,
                task_key,
                "settle",
                "write_unconfirmed",
                error_type=type(error).__name__,
            )
            return
        self._diagnose(
            episode_id,
            task_key,
            "settle",
            "projection_skipped" if entry_id is None else "write_completed",
            entry_id=entry_id,
        )

    def _diagnose(
        self,
        episode_id: str,
        task_key: str | None,
        operation: str,
        status: str,
        *,
        entry_id: str | None = None,
        error_type: str | None = None,
    ) -> None:
        # Domain diagnostics share the session's sequence and durable journal.
        # Recovery ignores this kind; only write_intent/write_committed govern
        # recovery. Do not make diagnostic persistence a prerequisite for memory.
        record = {
            "kind": "robotics_episode_memory",
            "episode_id": episode_id,
            "task_key": task_key,
            "operation": operation,
            "status": status,
            "entry_id": entry_id,
            "error_type": error_type,
        }
        try:
            self._session._append_journal(record)
        except Exception:
            logger.exception("robotics episode memory diagnostic failed; episode result preserved")


def build_robotics_episode_memory(
    config: RoboticsRunConfig,
    *,
    root: Path | None = None,
) -> RoboticsEpisodeMemory | None:
    """Build the episode memory a robotics evaluation run was configured for.

    Returns ``None`` when the run declares no ``memory`` block, which keeps the
    default route byte-identical. A declared block is honored or refused, never
    silently ignored.

    ``root`` is the run root the caller actually resolved. ``run_robotics_evaluation``
    accepts a ``workdir`` that overrides ``output.directory``, and the journal
    has to follow the manifests, Episodes, and report it belongs to: reading it
    from a different directory would let a stale journal carrying the same
    ``run_id`` be recovered into a fresh run.
    """

    memory = config.memory
    if memory is None:
        return None
    if not isinstance(memory, MemoryConfig):
        raise ConfigError("run.memory must be a MemoryConfig")
    if config.execution.scope == "formal":
        # Memory shares one task's outcomes across its rollouts. Formal scores
        # are only meaningful when rollouts are independent samples, so this
        # combination is rejected before the first episode rather than
        # producing a number nobody can compare.
        raise ConfigError(
            "robotics_evaluation with execution.scope='formal' cannot enable memory: "
            "recall shares evidence across the rollouts a formal score samples"
        )
    profile = config.evaluation_profile
    if profile is None:
        raise ConfigError("robotics_evaluation memory requires an evaluation_profile")
    directory = root if root is not None else config.output.directory
    if not isinstance(directory, Path):
        raise ConfigError("robotics_evaluation memory requires output.directory")
    run_id = config.execution.run_id
    if not isinstance(run_id, str) or not run_id.strip():
        raise ConfigError("robotics_evaluation memory requires execution.run_id")
    session = WorkflowMemorySession(
        memory,
        # The profile is the memory generation: a new benchmark authority means
        # earlier outcomes describe a different task, and they retire with it.
        # The id alone does not carry that authority -- two custom profiles may
        # share one id while differing in benchmark revision, task ordering,
        # horizons, or seeds, and under cross_run they would retrieve each
        # other's persistent outcomes. The digest is the full benchmark
        # semantics, so it is what separates them.
        workflow_name=f"evaluation:{profile.profile_id}:{evaluation_profile_digest(profile)}",
        run_id=run_id,
        journal_path=directory / "workflow-memory.jsonl",
    )
    return RoboticsEpisodeMemory(session, controller_outcomes=True)


__all__ = [
    "RoboticsEpisodeMemory",
    "build_robotics_episode_memory",
    "read_episode_memory_diagnostics",
]


def read_episode_memory_diagnostics(path: Path, *, run_id: str, episode_ids: list[str]) -> dict:
    """Interpret recorded outcomes without replaying writes or inferring retrieval hits."""
    episodes = {identity: {"status": "unavailable", "events": []} for identity in episode_ids}
    result = {
        "scope": "logical_episode",
        "status": "unavailable",
        "episodes": episodes,
        "rejections": [],
        "retrieval_hits": None,
    }
    try:
        records = read_journal_records(path)
    except OSError:
        return result
    except JournalDecodeError as error:
        result["rejections"].append({"line": error.line_number, "code": "invalid_journal_event"})
        return result
    intents, committed = set(), set()
    last_sequence = 0
    for record in records:
        index, event = record.line_number, record.value
        try:
            if not isinstance(event, dict):
                raise ValueError("invalid_event")
            if event.get("run_id") != run_id:
                raise ValueError("run_identity_mismatch")
            sequence = event.get("sequence")
            if event.get("version") != 1 or type(sequence) is not int or sequence <= last_sequence:
                raise ValueError("invalid_sequence")
            last_sequence = sequence
            kind, entry_id = event.get("kind"), event.get("entry_id")
            if kind in {"write_intent", "write_committed"}:
                if not isinstance(entry_id, str) or not entry_id:
                    raise ValueError("invalid_entry_id")
                (intents if kind == "write_intent" else committed).add(entry_id)
            if kind != "robotics_episode_memory":
                continue
            episode_id = event.get("episode_id")
            if episode_id not in episodes or event.get("status") not in _DIAGNOSTIC_STATUSES.get(
                event.get("operation"), set()
            ):
                raise ValueError("invalid_diagnostic")
            if event["status"] == "write_completed" and (
                entry_id not in intents or entry_id not in committed
            ):
                raise ValueError("unconfirmed_commit_reference")
            episodes[episode_id]["events"].append(
                {
                    key: event.get(key)
                    for key in (
                        "sequence",
                        "operation",
                        "status",
                        "entry_id",
                        "error_type",
                        "task_key",
                        "execution",
                    )
                }
            )
            episodes[episode_id]["status"] = "partial"
        except (ValueError, TypeError):
            result["rejections"].append({"line": index, "code": "invalid_journal_event"})
    if any(row["events"] for row in episodes.values()):
        result["status"] = "partial"
    return result
