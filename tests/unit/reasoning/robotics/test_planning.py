"""Evaluation profile contracts and the episode schedules derived from them."""

from __future__ import annotations

from dataclasses import replace

import pytest

from alphaapollo.domains.robotics.planning.controller import EpisodeSpec
from alphaapollo.domains.robotics.planning.planning import (
    EvaluationCoverage,
    EvaluationPlanRequest,
    PlanConfigurationError,
    PreparedRobotRow,
    PreparedRobotRowError,
    build_episode_plan,
)
from alphaapollo.domains.robotics.planning.profile import (
    ProfileError,
    RobotEvaluationProfile,
    RobotSuiteProfile,
    evaluation_profile_digest,
    is_canonical_robot_evaluation_profile,
    validate_reserved_robot_evaluation_profile,
)


def _profile(**changes: object) -> RobotEvaluationProfile:
    values: dict[str, object] = {
        "profile_id": "test_libero_v1",
        "authority_revision": "authority-1",
        "benchmark": "libero",
        "benchmark_revision": "benchmark-1",
        "rollouts_per_task": 2,
        "numpy_seed": 7,
        "simulator_seed": 11,
        "simulator_seed_scope": "task_environment",
        "camera_height": 256,
        "camera_width": 256,
        "settling_action": (0.0,) * 7,
        "settling_steps": 1,
        "prediction_horizon": 2,
        "replan_steps": 1,
        "invalid_episode_retries": 0,
        "initial_state_selection": "rollout_index_mod_available",
        "suites": (RobotSuiteProfile("suite_a", task_count=1, policy_horizon=20),),
        "success_metric": "backend_task_success",
    }
    values.update(changes)
    return RobotEvaluationProfile(**values)  # type: ignore[arg-type]


def _row(
    state_index: int,
    *,
    task_index: int = 0,
    suite: str = "suite_a",
    task_name: str | None = None,
    **metadata_changes: object,
) -> PreparedRobotRow:
    metadata: dict[str, object] = {
        "suite": suite,
        "task_order_index": 0,
        "task_index": task_index,
        "task_name": task_name or f"task_{task_index}",
        "initial_state_index": state_index,
        "source_revision": "benchmark-1",
    }
    metadata.update(metadata_changes)
    return PreparedRobotRow(
        input_id=f"row-{suite}-{task_index}-{state_index}",
        problem="perform task",
        instruction="perform task",
        benchmark="libero",
        environment_version="libero-v1",
        backend_metadata=metadata,
    )


def _request(
    rows: tuple[PreparedRobotRow, ...],
    *,
    profile: RobotEvaluationProfile | None = None,
    coverage: EvaluationCoverage | None = None,
    requested_scope: str = "diagnostic",
    formal_execution: bool = False,
    task_validator: object = None,
) -> EvaluationPlanRequest:
    return EvaluationPlanRequest(
        run_id="run",
        requested_scope=requested_scope,  # type: ignore[arg-type]
        profile=profile or _profile(),
        coverage=coverage or EvaluationCoverage(suites=("suite_a",)),
        rows=rows,
        driver_identity="driver-v1",
        formal_execution=formal_execution,
        task_validator=task_validator,  # type: ignore[arg-type]
    )


def test_optional_episode_deadline_binds_profile_plan_and_configuration() -> None:
    from alphaapollo.workflows.setup.robotics.config import (
        _parse_robot_evaluation_profile_record,
    )

    default = _profile()
    assert "episode_timeout_s" not in default.to_dict()
    assert evaluation_profile_digest(default) == evaluation_profile_digest(
        replace(default, episode_timeout_s=None)
    )
    timed = replace(default, episode_timeout_s=10800)
    assert evaluation_profile_digest(timed) != evaluation_profile_digest(default)
    assert _parse_robot_evaluation_profile_record(timed.to_dict()).to_dict() == timed.to_dict()
    plan = build_episode_plan(_request((_row(0), _row(1)), profile=timed))
    assert len(plan) == 2
    assert all(episode.episode_timeout_s == 10800 for episode in plan)
    assert all(episode.to_dict()["episode_timeout_s"] == 10800 for episode in plan)
    assert all(episode.profile_digest == evaluation_profile_digest(timed) for episode in plan)


def test_model_call_exclusion_binds_profile_plan_and_configuration() -> None:
    from alphaapollo.workflows.config import ConfigError
    from alphaapollo.workflows.setup.robotics.config import (
        _parse_robot_evaluation_profile_record,
    )

    timed = replace(_profile(), episode_timeout_s=6000)
    assert "episode_timeout_excludes_model_calls" not in timed.to_dict()
    excluding = replace(timed, episode_timeout_excludes_model_calls=True)
    assert excluding.to_dict()["episode_timeout_excludes_model_calls"] is True
    assert evaluation_profile_digest(excluding) != evaluation_profile_digest(timed)
    parsed = _parse_robot_evaluation_profile_record(excluding.to_dict())
    assert parsed.to_dict() == excluding.to_dict()
    plan = build_episode_plan(_request((_row(0),), profile=excluding))
    assert plan and all(episode.episode_timeout_excludes_model_calls for episode in plan)
    assert all(e.to_dict()["episode_timeout_excludes_model_calls"] is True for e in plan)
    with pytest.raises(ProfileError, match="requires episode_timeout_s"):
        _profile(episode_timeout_excludes_model_calls=True)
    with pytest.raises(ProfileError, match="must be a bool"):
        _profile(episode_timeout_s=6000, episode_timeout_excludes_model_calls="yes")
    with pytest.raises(ConfigError, match="must be a bool"):
        _parse_robot_evaluation_profile_record(
            {**timed.to_dict(), "episode_timeout_excludes_model_calls": 1}
        )


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "10800", float("nan"), float("inf")])
def test_episode_deadline_requires_positive_integer_seconds(value) -> None:
    with pytest.raises(ProfileError, match="episode_timeout_s"):
        _profile(episode_timeout_s=value)


@pytest.mark.parametrize("requested_scope", ["diagnostic", "formal"])
def test_subset_profile_ignores_other_prepared_suites(requested_scope: str) -> None:
    selected = (_row(0), _row(1))
    plan = build_episode_plan(
        _request(
            (*selected, _row(0, suite="suite_b"), _row(1, suite="suite_b")),
            requested_scope=requested_scope,
        )
    )
    expected = build_episode_plan(_request(selected, requested_scope=requested_scope))
    assert plan == expected
    assert [episode.policy_horizon for episode in plan] == [20, 20]


def test_episode_plan_preserves_profile_rollout_and_initial_state_order() -> None:
    plan = build_episode_plan(_request((_row(1), _row(0))))

    assert all(isinstance(episode, EpisodeSpec) for episode in plan)
    assert [episode.episode_id for episode in plan] == [
        "run:suite_a:000:000",
        "run:suite_a:000:001",
    ]
    assert [episode.rollout_index for episode in plan] == [0, 1]
    assert [episode.initial_state_index for episode in plan] == [0, 1]
    assert [episode.task.task_id for episode in plan] == [
        "row-suite_a-0-0",
        "row-suite_a-0-1",
    ]
    assert {episode.profile_digest for episode in plan} == {evaluation_profile_digest(_profile())}
    assert plan[0].settling_action.provenance == {"evaluation_profile_id": "test_libero_v1"}


def test_coverage_selects_tasks_and_rollouts_without_reordering_profile_schedule() -> None:
    profile = _profile(
        rollouts_per_task=3,
        suites=(RobotSuiteProfile("suite_a", task_count=2, policy_horizon=20),),
    )
    coverage = EvaluationCoverage(
        suites=("suite_a",),
        tasks=("suite_a:1:task_1",),
        rollouts=(2, 0),
    )

    plan = build_episode_plan(
        _request(
            (_row(0, task_index=1), _row(0, task_index=0)),
            profile=profile,
            coverage=coverage,
        )
    )

    assert [(episode.task_index, episode.rollout_index) for episode in plan] == [
        (1, 0),
        (1, 2),
    ]
    assert [episode.initial_state_index for episode in plan] == [0, 0]


def test_formal_plan_schedules_only_the_profiles_formal_suites() -> None:
    profile = _profile(
        suites=(
            RobotSuiteProfile("suite_a", task_count=1, policy_horizon=20),
            RobotSuiteProfile(
                "suite_b",
                task_count=1,
                policy_horizon=10,
                formal_score=False,
            ),
        )
    )
    complete = _request(
        (_row(0), _row(0, suite="suite_b")),
        profile=profile,
        coverage=EvaluationCoverage(suites=("suite_a",)),
        requested_scope="formal",
        formal_execution=True,
    )

    plan = build_episode_plan(complete)

    assert [episode.suite for episode in plan] == ["suite_a", "suite_a"]
    assert [episode.formal_scope for episode in plan] == [True, True]
    with pytest.raises(PlanConfigurationError, match="exactly.*formal Suites.*canonical order"):
        build_episode_plan(
            _request(
                (_row(0), _row(0, suite="suite_b")),
                profile=profile,
                coverage=EvaluationCoverage(suites=("suite_a", "suite_b")),
                requested_scope="formal",
                formal_execution=True,
            )
        )


def test_formal_plan_requires_formal_suites_in_canonical_profile_order() -> None:
    profile = _profile(
        suites=(
            RobotSuiteProfile("suite_a", task_count=1, policy_horizon=20),
            RobotSuiteProfile("suite_b", task_count=1, policy_horizon=10),
        )
    )

    with pytest.raises(PlanConfigurationError, match="canonical order"):
        build_episode_plan(
            _request(
                (_row(0), _row(0, suite="suite_b")),
                profile=profile,
                coverage=EvaluationCoverage(suites=("suite_b", "suite_a")),
                requested_scope="formal",
                formal_execution=True,
            )
        )


def test_formal_plan_requires_every_task_in_each_formal_suite() -> None:
    profile = _profile(suites=(RobotSuiteProfile("suite_a", task_count=2, policy_horizon=20),))

    with pytest.raises(PlanConfigurationError, match="every Profile Task in suite_a"):
        build_episode_plan(
            _request(
                (_row(0),),
                profile=profile,
                requested_scope="formal",
                formal_execution=True,
            )
        )


def test_formal_plan_rejects_a_prepared_task_order_outside_the_profile() -> None:
    with pytest.raises(
        PreparedRobotRowError,
        match=r"task_order_index 7 does not match Profile task_order_index 0",
    ):
        build_episode_plan(
            _request(
                (_row(0, task_order_index=7),),
                requested_scope="formal",
                formal_execution=True,
            )
        )


@pytest.mark.parametrize(
    ("coverage", "match"),
    [
        (EvaluationCoverage(suites=("missing",)), "absent from the Profile"),
        (
            EvaluationCoverage(suites=("suite_a",), tasks=("suite_a:4:missing",)),
            "unknown or outside",
        ),
        (
            EvaluationCoverage(suites=("suite_a",), rollouts=(2,)),
            "outside the Profile's rollouts_per_task",
        ),
    ],
)
def test_plan_rejects_unknown_profile_coverage(
    coverage: EvaluationCoverage,
    match: str,
) -> None:
    with pytest.raises(PlanConfigurationError, match=match):
        build_episode_plan(_request((_row(0),), coverage=coverage))


def test_every_requested_suite_must_have_prepared_tasks() -> None:
    profile = _profile(
        suites=(
            RobotSuiteProfile("suite_a", task_count=1, policy_horizon=20),
            RobotSuiteProfile("suite_b", task_count=1, policy_horizon=10),
        )
    )

    with pytest.raises(PlanConfigurationError, match="Suites with no prepared Tasks.*suite_b"):
        build_episode_plan(
            _request(
                (_row(0),),
                profile=profile,
                coverage=EvaluationCoverage(suites=("suite_a", "suite_b")),
            )
        )


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ((replace(_row(0), problem="different"),), "public problem does not match"),
        ((replace(_row(0), benchmark="othersim"),), "does not match Profile benchmark"),
        (
            (
                replace(
                    _row(0),
                    backend_metadata={**_row(0).backend_metadata, "source_revision": "x"},
                ),
            ),
            "does not match Profile benchmark_revision",
        ),
        ((_row(1),), "contiguous from zero"),
        ((_row(0), _row(0)), "duplicate Initial State"),
        ((_row(0, prediction_horizon=10),), "Profile-owned field"),
    ],
)
def test_invalid_prepared_rows_fail_before_episode_construction(
    rows: tuple[PreparedRobotRow, ...],
    match: str,
) -> None:
    with pytest.raises(PreparedRobotRowError, match=match):
        build_episode_plan(_request(rows))


def test_initial_states_must_agree_on_task_metadata() -> None:
    changed = replace(
        _row(1),
        backend_metadata={**_row(1).backend_metadata, "asset": "changed"},
    )

    with pytest.raises(PreparedRobotRowError, match="disagree on Task metadata"):
        build_episode_plan(_request((_row(0), changed)))


def test_rollout_index_selection_requires_enough_initial_states() -> None:
    profile = _profile(initial_state_selection="rollout_index")

    with pytest.raises(PreparedRobotRowError, match="has 1 Initial States.*requires 2"):
        build_episode_plan(_request((_row(0),), profile=profile))


def test_prepared_row_payload_projection_is_explicit_and_immutable() -> None:
    payload = {
        "instruction": "perform task",
        "benchmark": "libero",
        "environment_version": "libero-v1",
        "backend_metadata": {
            "suite": "suite_a",
            "task_index": 0,
            "task_name": "task_0",
            "initial_state_index": 0,
            "source_revision": "benchmark-1",
            "nested": {"values": [1]},
        },
    }
    row = PreparedRobotRow.from_task_payload(
        input_id="row-0",
        problem="perform task",
        task_payload=payload,
        row_index=0,
    )
    payload["backend_metadata"]["nested"]["values"].append(2)  # type: ignore[index,union-attr]

    assert row.backend_metadata["nested"]["values"] == (1,)
    with pytest.raises(TypeError, match="do not support mutation"):
        row.backend_metadata["suite"] = "changed"  # type: ignore[index]
    with pytest.raises(PreparedRobotRowError, match="missing task payload field 'benchmark'"):
        PreparedRobotRow.from_task_payload(
            input_id="row-0",
            problem="perform task",
            task_payload={"instruction": "perform task"},
            row_index=0,
        )


def _robocasa_stream_request(**metadata_changes):
    profile = _profile(
        benchmark="robocasa",
        initial_state_selection="task_stream",
        settling_steps=0,
        simulator_seed=7,
        rollouts_per_task=3,
    )
    metadata = dict(_row(0).backend_metadata)
    metadata.pop("initial_state_index")
    metadata.update(protocol="openpi", split="pretrain", max_episode_steps=12)
    metadata.update(metadata_changes)
    row = replace(_row(0), benchmark="robocasa", backend_metadata=metadata)
    return _request((row,), profile=profile)


def test_robocasa_stream_expands_one_task_into_ordered_unseeded_resets():
    plan = build_episode_plan(_robocasa_stream_request())
    assert [spec.initial_state_index for spec in plan] == [0, 1, 2]
    assert [spec.reset_seed for spec in plan] == [7, 7, 7]
    assert [spec.policy_horizon for spec in plan] == [12, 12, 12]
    assert all(spec.settling_steps == 0 for spec in plan)
    assert all(spec.task.backend_metadata["max_episode_steps"] == 12 for spec in plan)


@pytest.mark.parametrize("extra", [-1, True, 1.5, "1000"])
def test_robocasa_stream_rejects_invalid_horizon_extension(extra):
    with pytest.raises(PreparedRobotRowError, match="extra_episode_steps"):
        build_episode_plan(_robocasa_stream_request(extra_episode_steps=extra))


def test_robocasa_horizon_extension_is_diagnostic_only():
    request = _robocasa_stream_request(max_episode_steps=17, extra_episode_steps=5)
    assert all(spec.policy_horizon == 17 for spec in build_episode_plan(request))
    with pytest.raises(PreparedRobotRowError, match="requires official horizons"):
        build_episode_plan(replace(request, requested_scope="formal"))


def _libero_stream_request(**metadata_changes):
    profile = _profile(initial_state_selection="task_stream", rollouts_per_task=3)
    metadata = dict(_row(0).backend_metadata)
    metadata.pop("initial_state_index")
    metadata.update(protocol="openpi", action_format="libero_7d", initial_state_count=50)
    metadata.update(metadata_changes)
    row = replace(_row(0), backend_metadata=metadata)
    return _request((row,), profile=profile)


def test_libero_stream_expands_one_task_using_profile_horizon():
    plan = build_episode_plan(_libero_stream_request())
    assert [spec.initial_state_index for spec in plan] == [0, 1, 2]
    assert [spec.policy_horizon for spec in plan] == [20, 20, 20]
    assert all("initial_state_index" not in spec.task.backend_metadata for spec in plan)


@pytest.mark.parametrize(
    "field",
    [
        "initial_state_index",
        "max_episode_steps",
        "policy_horizon",
        "settling_action",
        "settling_steps",
        "simulator_seed",
    ],
)
def test_libero_stream_rejects_legacy_or_profile_owned_fields(field):
    with pytest.raises(PreparedRobotRowError):
        build_episode_plan(_libero_stream_request(**{field: 0}))


def test_libero_stream_requires_enough_initial_states():
    with pytest.raises(PreparedRobotRowError, match="initial_state_count"):
        build_episode_plan(_libero_stream_request(initial_state_count=2))


@pytest.mark.parametrize("rollouts", [(1,), (0, 2)])
def test_robocasa_stream_rejects_skipped_resets(rollouts):
    request = _robocasa_stream_request()
    request = replace(request, coverage=EvaluationCoverage(suites=("suite_a",), rollouts=rollouts))
    with pytest.raises(PlanConfigurationError, match="contiguous prefix"):
        build_episode_plan(request)


@pytest.mark.parametrize("field", ["scenario_index", "simulator_seed", "layout_id"])
def test_robocasa_stream_rejects_legacy_scene_rows(field):
    with pytest.raises(PreparedRobotRowError, match="regenerate legacy"):
        build_episode_plan(_robocasa_stream_request(**{field: 0}))


def _validation_profile(**changes: object) -> RobotEvaluationProfile:
    return _profile(
        **{"suites": (RobotSuiteProfile("suite_a", task_count=2, policy_horizon=20),), **changes}
    )


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"profile_id": "invalid id"}, "letters, numbers"),
        ({"task_order_index": True}, "non-negative int"),
        ({"task_order_index": -1}, "non-negative int"),
        ({"rollouts_per_task": 0}, "positive int"),
        ({"simulator_seed": True}, "non-negative int"),
        ({"simulator_seed_scope": "run"}, "task_environment.*episode"),
        ({"settling_action": ()}, "must not be empty"),
        ({"settling_action": (0.0,) * 6 + (True,)}, "must be numeric"),
        ({"settling_action": (0.0,) * 6 + (float("nan"),)}, "must be finite"),
        ({"replan_steps": 3}, "cannot exceed"),
        ({"initial_state_selection": "random"}, "unsupported"),
        ({"success_metric": "reported_success"}, "backend_task_success"),
        ({"suites": ()}, "must contain RobotSuiteProfile"),
    ],
)
def test_profile_rejects_invalid_benchmark_semantics(
    changes: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ProfileError, match=match):
        _validation_profile(**changes)


def test_profile_digest_matches_the_existing_canonical_json_identity() -> None:
    profile = _validation_profile()
    same = _validation_profile()
    changed = replace(profile, replan_steps=2)
    reordered = replace(profile, task_order_index=1)

    assert evaluation_profile_digest(profile) == (
        "09e5065a4a2497dc3ddb780af37031a5281208a27bd5638b86f40824646b5084"
    )
    assert evaluation_profile_digest(profile) == evaluation_profile_digest(same)
    assert evaluation_profile_digest(profile) != evaluation_profile_digest(changed)
    assert evaluation_profile_digest(profile) != evaluation_profile_digest(reordered)
    with pytest.raises(TypeError, match="RobotEvaluationProfile"):
        evaluation_profile_digest(object())  # type: ignore[arg-type]


def test_canonical_comparison_uses_an_explicit_workflow_loaded_authority() -> None:
    canonical = _validation_profile()
    changed = replace(canonical, rollouts_per_task=1)

    assert is_canonical_robot_evaluation_profile(canonical, canonical)
    assert not is_canonical_robot_evaluation_profile(changed, canonical)
    assert not is_canonical_robot_evaluation_profile(canonical, None)
    validate_reserved_robot_evaluation_profile(canonical, canonical)
    validate_reserved_robot_evaluation_profile(canonical, None)
    with pytest.raises(ProfileError, match="reserved for the packaged Profile"):
        validate_reserved_robot_evaluation_profile(changed, canonical)


def test_reserved_profile_comparison_refuses_the_wrong_authority_identity() -> None:
    with pytest.raises(ProfileError, match="canonical profile_id.*does not match"):
        validate_reserved_robot_evaluation_profile(
            _validation_profile(profile_id="custom_v1"),
            _validation_profile(profile_id="reserved_v1"),
        )


def test_robocasa_requires_official_task_stream_and_no_settling():
    profile = _validation_profile(
        benchmark="robocasa", settling_steps=0, initial_state_selection="task_stream"
    )
    assert profile.settling_steps == 0
    for changes in (
        {"settling_steps": 1},
        {"simulator_seed_scope": "episode"},
        {"invalid_episode_retries": 1},
        {"initial_state_selection": "rollout_index"},
    ):
        with pytest.raises(ProfileError):
            replace(profile, **changes)


def test_libero_task_stream_requires_task_scoped_seed_and_no_retries():
    profile = _profile(initial_state_selection="task_stream")
    assert profile.initial_state_selection == "task_stream"
    for changes in (
        {"simulator_seed_scope": "episode"},
        {"invalid_episode_retries": 1},
    ):
        with pytest.raises(ProfileError, match="task_stream"):
            replace(profile, **changes)


def test_declared_libero_stream_start_selects_one_paired_state_without_prefix_replay():
    request = _libero_stream_request()
    profile = replace(request.profile, task_stream_start=2, simulator_seed=2, numpy_seed=2)
    coverage = EvaluationCoverage(suites=("suite_a",), rollouts=(2,))
    [episode] = build_episode_plan(replace(request, profile=profile, coverage=coverage))
    assert episode.rollout_index == episode.initial_state_index == episode.reset_seed == 2
    assert profile.to_dict()["task_stream_start"] == 2
    assert "task_stream_start" not in request.profile.to_dict()
    assert evaluation_profile_digest(profile) != evaluation_profile_digest(request.profile)
    with pytest.raises(PlanConfigurationError, match="explicit rollout"):
        build_episode_plan(replace(request, profile=profile))
    with pytest.raises(PlanConfigurationError, match="declared"):
        build_episode_plan(
            replace(request, profile=profile, coverage=replace(coverage, rollouts=(1,)))
        )
    with pytest.raises(PlanConfigurationError, match="contiguous prefix"):
        build_episode_plan(replace(request, coverage=coverage))


@pytest.mark.parametrize("start", [True, -1, 1.5, 3, 50])
def test_invalid_declared_stream_start_is_refused(start):
    with pytest.raises(ProfileError, match="task_stream_start"):
        replace(_libero_stream_request().profile, task_stream_start=start)


def test_non_libero_stream_cannot_change_its_start():
    with pytest.raises(ProfileError, match="task_stream_start"):
        replace(_robocasa_stream_request().profile, task_stream_start=1)
