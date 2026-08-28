from __future__ import annotations

from dataclasses import replace

import pytest

from alphaapollo.common.execution.robotics import (
    BackendRobotEpisode,
    EpisodeResetContext,
    RobotAction,
    RobotEpisode,
    RobotObservation,
    RobotProtocolError,
    RobotTask,
    RobotTransition,
    is_robot_episode,
)
from alphaapollo.common.execution.robotics.backends import FakeBackend
from alphaapollo.reasoning.robotics import EpisodeInteraction


def _observation(step: int) -> RobotObservation:
    return RobotObservation(state={"step": step})


def _transition(step: int) -> RobotTransition:
    return RobotTransition(
        observation=_observation(step),
        steps_used=step,
        terminated=False,
        truncated=False,
        success=None,
    )


def _action(name: str = "move") -> RobotAction:
    return RobotAction(kind=name, provenance={"provider": "test"})


def _task() -> RobotTask:
    return RobotTask(
        task_id="row-0",
        benchmark="libero",
        instruction="put the object away",
        environment_version="libero-v1",
    )


def _context() -> EpisodeResetContext:
    return EpisodeResetContext(
        episode_id="run:suite:000:000",
        initial_state_index=0,
        simulator_seed=7,
    )


class _CountingBackend(FakeBackend):
    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.reset_calls = 0
        self.close_calls = 0

    def reset(self, task: RobotTask, context: EpisodeResetContext):  # type: ignore[no-untyped-def]
        self.reset_calls += 1
        return super().reset(task, context)

    def close(self) -> None:
        self.close_calls += 1
        super().close()


def _started_interaction(
    *,
    policy_horizon: int = 2,
    backend_type: type[_CountingBackend] = _CountingBackend,
) -> tuple[EpisodeInteraction, _CountingBackend]:
    backend = backend_type(
        initial_observation=_observation(0),
        transitions=(_transition(1), _transition(2), _transition(3)),
        reset_info={"source": "controller-reset"},
    )
    reset = backend.reset(_task(), _context())
    settling = backend.execute(_action("settle"))
    interaction = EpisodeInteraction(
        backend=backend,
        task=_task(),
        reset_context=_context(),
        reset=reset,
        observation=settling.observation,
        policy_horizon=policy_horizon,
    )
    return interaction, backend


def test_proxy_reset_attaches_without_resetting_or_owning_the_raw_backend() -> None:
    interaction, backend = _started_interaction()

    proxy = interaction.attach_backend()
    attached = proxy.reset(_task(), _context())

    assert backend.reset_calls == 1
    assert attached.observation == _observation(1)
    assert attached.info == {"source": "controller-reset"}
    assert proxy.steps_used == 0

    proxy.close()

    assert backend.close_calls == 0
    assert backend.observe() == _observation(1)
    with pytest.raises(RuntimeError, match="exactly one"):
        interaction.attach_backend()


def test_proxy_rejects_a_reset_context_that_does_not_match_the_controller() -> None:
    interaction, backend = _started_interaction()
    proxy = interaction.attach_backend()

    with pytest.raises(RobotProtocolError, match="reset context"):
        proxy.reset(
            _task(),
            replace(_context(), initial_state_index=1),
        )

    assert backend.reset_calls == 1
    assert backend.steps_used == 1


def test_proxy_reports_policy_relative_steps_and_synthetic_horizon() -> None:
    interaction, backend = _started_interaction(policy_horizon=1)
    proxy = interaction.attach_backend()
    proxy.reset(_task(), _context())

    transition = proxy.execute(_action("policy"))

    assert transition.steps_used == 1
    assert transition.truncated is True
    assert transition.success is False
    assert transition.termination_reason == "policy_horizon_exhausted"
    assert proxy.steps_used == 1
    assert proxy.truncated is True
    assert proxy.success is False
    assert backend.steps_used == 2
    assert backend.truncated is False
    assert backend.success is None

    assert len(interaction.actions) == 1
    assert interaction.actions[0].raw_steps_before == 1
    assert interaction.actions[0].transition == _transition(2)
    assert len(interaction.action_attempts) == 1
    assert interaction.action_attempts[0].consumed is True
    with pytest.raises(RuntimeError, match="terminal"):
        proxy.execute(_action("too-late"))


def test_public_episode_composes_without_a_second_reset_or_backend_close() -> None:
    interaction, backend = _started_interaction(policy_horizon=1)
    episode: RobotEpisode = BackendRobotEpisode(
        backend=interaction.attach_backend(),
        task=_task(),
        reset_context=_context(),
    )

    reset = episode.reset()
    transition = episode.execute(_action("policy"))

    assert is_robot_episode(episode)
    assert backend.reset_calls == 1
    assert reset.status.episode_steps_used == 0
    assert reset.status.reset_settle_steps == 1
    assert transition.simulator_steps_executed == 1
    assert transition.status.episode_steps_used == 1
    assert transition.status.reset_settle_steps == 1
    assert transition.truncated is True
    assert transition.termination_reason == "policy_horizon_exhausted"
    assert len(backend.actions) == 2
    assert len(interaction.actions) == 1

    episode.close()

    assert backend.close_calls == 0


class _MismatchedObservationBackend(_CountingBackend):
    def execute(self, action: RobotAction) -> RobotTransition:
        transition = super().execute(action)
        if self.steps_used == 1:
            return transition
        return replace(transition, observation=_observation(999))


def test_transition_mismatch_is_latched_after_preserving_consumed_attempt() -> None:
    interaction, _backend = _started_interaction(backend_type=_MismatchedObservationBackend)
    proxy = interaction.attach_backend()
    proxy.reset(_task(), _context())

    with pytest.raises(RobotProtocolError, match="observation disagrees"):
        proxy.execute(_action())

    assert isinstance(interaction.fatal_error, RobotProtocolError)
    assert interaction.policy_steps == 1
    assert interaction.actions == ()
    assert len(interaction.action_attempts) == 1
    assert interaction.action_attempts[0].consumed is True
    assert interaction.action_attempts[0].error is not None
    with pytest.raises(RobotProtocolError, match="observation disagrees"):
        proxy.observe()


def test_raw_backend_mutation_outside_interaction_is_fatal() -> None:
    interaction, backend = _started_interaction()
    backend.execute(_action("bypass"))

    with pytest.raises(RobotProtocolError, match="outside EpisodeInteraction"):
        interaction.execute_policy(_action("controller"))

    assert isinstance(interaction.fatal_error, RobotProtocolError)
    assert interaction.policy_steps == 0
    assert len(interaction.action_attempts) == 1
    assert interaction.action_attempts[0].consumed is False


def _nested_reset_info() -> dict[str, object]:
    """Reset evidence shaped like the real LIBERO Backend's, which nests mappings."""

    return {
        "reset_context": {"episode_id": "run:suite:000:000", "initial_state_index": 0},
        "seed_lifecycle": {
            "simulator_seed_applied": True,
            "environment_reused": False,
            "seed_scope": "task_environment",
        },
    }


def _interaction_with_reset_info(info: dict[str, object]) -> EpisodeInteraction:
    backend = _CountingBackend(
        initial_observation=_observation(0),
        transitions=(_transition(1), _transition(2), _transition(3)),
        reset_info=info,
    )
    reset = backend.reset(_task(), _context())
    settling = backend.execute(_action("settle"))
    return EpisodeInteraction(
        backend=backend,
        task=_task(),
        reset_context=_context(),
        reset=reset,
        observation=settling.observation,
        policy_horizon=2,
    )


def test_proxy_reset_projects_nested_controller_reset_evidence() -> None:
    """Nested reset evidence must survive the attached public projection.

    The controller's evidence is already deeply frozen, so a shallow copy leaves
    nested mappingproxy values inside a DTO that deep copies its input.
    """

    interaction = _interaction_with_reset_info(_nested_reset_info())

    attached = interaction.attach_backend().reset(_task(), _context())

    assert attached.info == _nested_reset_info()


def test_proxy_execute_projects_nested_backend_transition_info() -> None:
    """The same projection must hold for a Backend that nests transition info."""

    native = {"official": {"success": False, "reward": 0.0}}
    backend = _CountingBackend(
        initial_observation=_observation(0),
        transitions=(
            _transition(1),
            replace(_transition(2), info=native),
            _transition(3),
        ),
        reset_info={"source": "controller-reset"},
    )
    reset = backend.reset(_task(), _context())
    settling = backend.execute(_action("settle"))
    interaction = EpisodeInteraction(
        backend=backend,
        task=_task(),
        reset_context=_context(),
        reset=reset,
        observation=settling.observation,
        policy_horizon=2,
    )
    proxy = interaction.attach_backend()
    proxy.reset(_task(), _context())

    transition = proxy.execute(_action("policy"))

    assert transition.info["official"] == {"success": False, "reward": 0.0}
    assert transition.info["episode_interaction"]["policy_steps_used"] == 1
