from __future__ import annotations

from collections.abc import Callable

import pytest

from alphaapollo.common.execution.robotics import (
    EpisodeResetContext,
    RobotAction,
    RobotObservation,
    RobotResetResult,
    RobotTask,
)
from alphaapollo.reasoning.robotics import evaluator as evaluator_module
from alphaapollo.reasoning.robotics.controller import (
    DriverDecision,
    EpisodeFailureStage,
    EpisodeOutcome,
    EpisodeResult,
    EpisodeSpec,
    EpisodeValidity,
)
from alphaapollo.reasoning.robotics.evaluator import (
    FatalRoboticsEvaluationError,
    RoboticsEvaluator,
)


def _spec(index: int, *, seed_scope: str = "task_environment") -> EpisodeSpec:
    return EpisodeSpec(
        episode_id=f"run:suite:{index:03d}:000",
        profile_id="profile-v1",
        profile_digest="a" * 64,
        suite="suite",
        task_uid=f"suite:{index}:task",
        task_index=index,
        rollout_index=0,
        initial_state_index=index + 2,
        reset_seed=index + 7,
        simulator_seed_scope=seed_scope,
        settling_action=RobotAction(kind="settle", provenance={"provider": "test"}),
        settling_steps=1,
        prediction_horizon=2,
        replan_steps=1,
        policy_horizon=2,
        requested_scope="diagnostic",
        formal_scope=False,
        run_manifest_digest="b" * 64,
        driver_identity="fake-v1",
        task=RobotTask(
            task_id=f"task-{index}",
            benchmark="libero",
            instruction=f"do task {index}",
            environment_version="libero-v1",
        ),
    )


def _result(spec: EpisodeSpec, validity: EpisodeValidity) -> EpisodeResult:
    if validity is EpisodeValidity.VALID:
        return EpisodeResult(
            spec=spec,
            validity=validity,
            outcome=EpisodeOutcome.FAILURE,
            failure_stage=None,
            terminal_reason="task_failure",
            actions=(),
            action_attempts=(),
            driver_attempts=(),
            reset=RobotResetResult(observation=RobotObservation(state={"step": 0})),
        )
    return EpisodeResult(
        spec=spec,
        validity=validity,
        outcome=None,
        failure_stage=EpisodeFailureStage.RESET,
        terminal_reason="reset_failed",
        actions=(),
        action_attempts=(),
        driver_attempts=(),
        error="test invalid Episode",
        reset=None,
    )


class _Method:
    def decide(self, _request: object) -> DriverDecision:
        return DriverDecision()


class _Backend:
    def __init__(self, reset_result: object | None = None) -> None:
        self.reset_result = (
            RobotResetResult(observation=RobotObservation(state={"step": 0}))
            if reset_result is None
            else reset_result
        )
        self.reset_calls: list[tuple[RobotTask, EpisodeResetContext]] = []

    def reset(self, task: RobotTask, context: EpisodeResetContext) -> object:
        self.reset_calls.append((task, context))
        return self.reset_result


def _evaluator(
    *,
    activate_backend: Callable[[], object],
    load_cached: Callable[[int, EpisodeSpec], str | None],
    persist: Callable[[int, EpisodeSpec, EpisodeResult, float], str],
    fatal_error: Callable[[], BaseException | None] = lambda: None,
    invalid_episode_retries: int = 0,
    numpy_seed: int | None = None,
) -> RoboticsEvaluator[str]:
    return RoboticsEvaluator(
        method=_Method(),
        activate_backend=activate_backend,  # type: ignore[arg-type]
        load_cached=load_cached,
        persist=persist,
        fatal_error=fatal_error,
        invalid_episode_retries=invalid_episode_retries,
        numpy_seed=numpy_seed,
    )


def test_complete_cache_is_loaded_before_any_backend_activation_or_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    specs = (_spec(0), _spec(1))
    monkeypatch.setattr(evaluator_module, "_seed_numpy", lambda seed: events.append(f"seed:{seed}"))
    monkeypatch.setattr(
        evaluator_module,
        "run_robot_episode",
        lambda *_args: pytest.fail("a cached Episode must not run"),
    )

    evaluator = _evaluator(
        activate_backend=lambda: pytest.fail("a complete cache must not activate a Backend"),
        load_cached=lambda index, _spec: events.append(f"load:{index}") or f"cached-{index}",
        persist=lambda *_args: pytest.fail("a cached Episode must not be persisted again"),
        numpy_seed=13,
    )

    assert evaluator.evaluate(specs) == ["cached-0", "cached-1"]
    assert events == ["seed:13", "load:0", "load:1"]


def test_mixed_cache_primes_only_cached_task_environment_episodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    backend = _Backend()
    specs = (_spec(0), _spec(1), _spec(2, seed_scope="episode"))
    cached = {0: "cached-0", 1: None, 2: "cached-2"}

    def load(index: int, _spec: EpisodeSpec) -> str | None:
        events.append(f"load:{index}")
        return cached[index]

    def activate() -> object:
        events.append("activate")
        return backend

    original_reset = backend.reset

    def reset(task: RobotTask, context: EpisodeResetContext) -> object:
        events.append(f"reset:{context.episode_id}")
        return original_reset(task, context)

    backend.reset = reset  # type: ignore[method-assign]
    persistence_started = False

    def run(
        spec: EpisodeSpec, _driver: object, selected_backend: object, *, retry_ordinal: int
    ) -> EpisodeResult:
        assert retry_ordinal == 0
        assert selected_backend is backend
        events.append(f"run:{spec.episode_id}")
        return _result(spec, EpisodeValidity.VALID)

    def persist(
        index: int,
        spec: EpisodeSpec,
        _result: EpisodeResult,
        elapsed_seconds: Callable[[], float],
    ) -> str:
        nonlocal persistence_started
        persistence_started = True
        assert elapsed_seconds() == 2.5
        events.append(f"persist:{index}:{spec.episode_id}")
        return f"fresh-{index}"

    monkeypatch.setattr(evaluator_module, "run_robot_episode", run)
    ticks = iter((10.0, 12.5))

    def monotonic() -> float:
        value = next(ticks)
        if value != 10.0:
            assert persistence_started
        return value

    monkeypatch.setattr(evaluator_module, "_monotonic", monotonic)

    evaluator = _evaluator(
        activate_backend=activate,
        load_cached=load,
        persist=persist,
    )

    assert evaluator.evaluate(specs) == ["cached-0", "fresh-1", "cached-2"]
    assert events == [
        "load:0",
        "load:1",
        "load:2",
        "activate",
        f"reset:{specs[0].episode_id}",
        f"run:{specs[1].episode_id}",
        f"persist:1:{specs[1].episode_id}",
    ]
    assert backend.reset_calls == [
        (
            specs[0].task,
            EpisodeResetContext(
                episode_id=specs[0].episode_id,
                initial_state_index=specs[0].initial_state_index,
                simulator_seed=specs[0].reset_seed,
            ),
        )
    ]


def test_invalid_episode_retries_until_valid_then_persists_only_final_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _spec(0)
    validities = iter(
        (
            EpisodeValidity.PROTOCOL_INVALID,
            EpisodeValidity.SYSTEM_INVALID,
            EpisodeValidity.VALID,
        )
    )
    attempts: list[EpisodeResult] = []
    fatal_checks = 0

    def run(*_args: object, retry_ordinal: int) -> EpisodeResult:
        assert retry_ordinal == len(attempts)
        result = _result(spec, next(validities))
        attempts.append(result)
        return result

    def fatal_error() -> None:
        nonlocal fatal_checks
        fatal_checks += 1
        return None

    persisted: list[EpisodeResult] = []
    monkeypatch.setattr(evaluator_module, "run_robot_episode", run)
    ticks = iter((2.0, 9.0))
    monkeypatch.setattr(evaluator_module, "_monotonic", lambda: next(ticks))
    evaluator = _evaluator(
        activate_backend=_Backend,
        load_cached=lambda *_args: None,
        persist=lambda _index, _spec, result, elapsed: (
            persisted.append(result) or f"stored:{elapsed()}"
        ),
        fatal_error=fatal_error,
        invalid_episode_retries=2,
    )

    assert evaluator.evaluate((spec,)) == ["stored:7.0"]
    assert [result.validity for result in attempts] == [
        EpisodeValidity.PROTOCOL_INVALID,
        EpisodeValidity.SYSTEM_INVALID,
        EpisodeValidity.VALID,
    ]
    assert persisted == [attempts[-1]]
    # One check after each invalid attempt and one after persistence.
    assert fatal_checks == 3


def test_retry_exhaustion_persists_the_last_invalid_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _spec(0)
    attempts = 0
    persisted: list[EpisodeResult] = []

    def run(*_args: object, retry_ordinal: int) -> EpisodeResult:
        nonlocal attempts
        attempts += 1
        return _result(spec, EpisodeValidity.EVIDENCE_INVALID)

    monkeypatch.setattr(evaluator_module, "run_robot_episode", run)
    evaluator = _evaluator(
        activate_backend=_Backend,
        load_cached=lambda *_args: None,
        persist=lambda _index, _spec, result, _wall: persisted.append(result) or "stored-invalid",
        invalid_episode_retries=1,
    )

    assert evaluator.evaluate((spec,)) == ["stored-invalid"]
    assert attempts == 2
    assert len(persisted) == 1
    assert persisted[0].validity is EpisodeValidity.EVIDENCE_INVALID


def test_fatal_latch_persists_then_stops_retries_and_later_resets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = (_spec(0), _spec(1))
    backend = _Backend()
    fatal: BaseException | None = None
    events: list[str] = []

    def run(spec: EpisodeSpec, *_args: object, retry_ordinal: int) -> EpisodeResult:
        nonlocal fatal
        events.append(f"run:{spec.episode_id}")
        fatal = TimeoutError("policy transport timed out")
        return _result(spec, EpisodeValidity.SYSTEM_INVALID)

    def persist(
        index: int,
        spec: EpisodeSpec,
        _result: EpisodeResult,
        _elapsed_seconds: Callable[[], float],
    ) -> str:
        events.append(f"persist:{index}:{spec.episode_id}")
        return "stored-fatal"

    monkeypatch.setattr(evaluator_module, "run_robot_episode", run)
    evaluator = _evaluator(
        activate_backend=lambda: backend,
        load_cached=lambda index, _spec: None if index == 0 else "cached-later",
        persist=persist,
        fatal_error=lambda: fatal,
        invalid_episode_retries=5,
    )

    with pytest.raises(FatalRoboticsEvaluationError) as raised:
        evaluator.evaluate(specs)

    assert raised.value.episode_index == 0
    assert raised.value.episode_id == specs[0].episode_id
    assert isinstance(raised.value.__cause__, TimeoutError)
    assert events == [f"run:{specs[0].episode_id}", f"persist:0:{specs[0].episode_id}"]
    assert backend.reset_calls == []


def test_each_fresh_episode_gets_its_own_wall_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = (_spec(0), _spec(1))
    walls: list[float] = []
    monkeypatch.setattr(
        evaluator_module,
        "run_robot_episode",
        lambda spec, *_args, retry_ordinal: _result(spec, EpisodeValidity.VALID),
    )
    ticks = iter((1.0, 3.5, 10.0, 14.0))
    monkeypatch.setattr(evaluator_module, "_monotonic", lambda: next(ticks))
    evaluator = _evaluator(
        activate_backend=_Backend,
        load_cached=lambda *_args: None,
        persist=lambda index, _spec, _result, elapsed: walls.append(elapsed()) or f"fresh-{index}",
    )

    assert evaluator.evaluate(specs) == ["fresh-0", "fresh-1"]
    assert walls == [2.5, 4.0]


def test_invalid_cached_prime_fails_before_a_later_fresh_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = (_spec(0), _spec(1))
    backend = _Backend(reset_result=object())
    monkeypatch.setattr(
        evaluator_module,
        "run_robot_episode",
        lambda *_args: pytest.fail("a later Episode must not run after an invalid cache prime"),
    )
    evaluator = _evaluator(
        activate_backend=lambda: backend,
        load_cached=lambda index, _spec: "cached" if index == 0 else None,
        persist=lambda *_args: pytest.fail("no result should be persisted"),
    )

    with pytest.raises(
        RuntimeError,
        match="Backend reset while priming a cached Episode returned invalid evidence",
    ):
        evaluator.evaluate(specs)

    assert len(backend.reset_calls) == 1


def test_cache_failure_does_not_activate_backend() -> None:
    specs = (_spec(0), _spec(1))
    activated = False

    def load(index: int, _spec: EpisodeSpec) -> None:
        if index == 1:
            raise ValueError("invalid cached evidence")
        return None

    def activate() -> object:
        nonlocal activated
        activated = True
        return _Backend()

    evaluator = _evaluator(
        activate_backend=activate,
        load_cached=load,
        persist=lambda *_args: "unused",
    )

    with pytest.raises(ValueError, match="invalid cached evidence"):
        evaluator.evaluate(specs)
    assert activated is False


@pytest.mark.parametrize(
    ("changes", "error", "match"),
    [
        ({"invalid_episode_retries": True}, TypeError, "must be an int"),
        ({"invalid_episode_retries": -1}, ValueError, "must be non-negative"),
        ({"numpy_seed": True}, TypeError, "must be an int or None"),
        ({"numpy_seed": -1}, ValueError, "must be non-negative"),
    ],
)
def test_constructor_rejects_invalid_retry_and_seed_values(
    changes: dict[str, object],
    error: type[Exception],
    match: str,
) -> None:
    kwargs: dict[str, object] = {
        "method": _Method(),
        "activate_backend": _Backend,
        "load_cached": lambda *_args: None,
        "persist": lambda *_args: "stored",
        "fatal_error": lambda: None,
        "invalid_episode_retries": 0,
        "numpy_seed": None,
    }
    kwargs.update(changes)
    with pytest.raises(error, match=match):
        RoboticsEvaluator(**kwargs)  # type: ignore[arg-type]


def test_schedule_is_validated_before_seeding_or_cache_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    touched = False

    def touch(*_args: object) -> None:
        nonlocal touched
        touched = True

    monkeypatch.setattr(evaluator_module, "_seed_numpy", touch)
    evaluator = _evaluator(
        activate_backend=_Backend,
        load_cached=touch,  # type: ignore[arg-type]
        persist=lambda *_args: "stored",
        numpy_seed=7,
    )

    with pytest.raises(TypeError, match=r"episodes\[1\] must be an EpisodeSpec"):
        evaluator.evaluate((_spec(0), "not-an-episode"))  # type: ignore[arg-type]
    assert touched is False


def test_fatal_callback_must_return_an_exception_or_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _spec(0)
    monkeypatch.setattr(
        evaluator_module,
        "run_robot_episode",
        lambda *_args, retry_ordinal: _result(spec, EpisodeValidity.SYSTEM_INVALID),
    )
    evaluator = _evaluator(
        activate_backend=_Backend,
        load_cached=lambda *_args: None,
        persist=lambda *_args: "stored",
        fatal_error=lambda: "fatal",  # type: ignore[return-value]
    )

    with pytest.raises(TypeError, match="must return a BaseException or None"):
        evaluator.evaluate((spec,))
