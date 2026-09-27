from __future__ import annotations

from dataclasses import replace

import pytest

from alphaapollo.reasoning.robotics.profile import (
    PROFILE_OWNED_OPTION_KEYS,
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
        "suites": (RobotSuiteProfile("suite_a", task_count=2, policy_horizon=20),),
        "success_metric": "backend_task_success",
    }
    values.update(changes)
    return RobotEvaluationProfile(**values)  # type: ignore[arg-type]


def test_profile_normalizes_semantics_and_exposes_suite_lookups() -> None:
    diagnostic = RobotSuiteProfile(
        "suite_b",
        task_count=1,
        policy_horizon=10,
        formal_score=False,
    )
    profile = _profile(
        settling_action=(0, 1, 2, 3, 4, 5, 6),
        suites=(_profile().suites[0], diagnostic),
    )

    assert profile.settling_action == (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    assert profile.task_order_index == 0
    assert profile.suite_names == ("suite_a", "suite_b")
    assert profile.formal_suite_names == ("suite_a",)
    assert profile.suite("suite_b") is diagnostic
    assert profile.to_dict()["suites"] == [
        {
            "name": "suite_a",
            "task_count": 2,
            "policy_horizon": 20,
            "formal_score": True,
        },
        {
            "name": "suite_b",
            "task_count": 1,
            "policy_horizon": 10,
            "formal_score": False,
        },
    ]
    assert profile.to_dict()["task_order_index"] == 0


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
        _profile(**changes)


def test_profile_rejects_duplicate_suites_and_unknown_lookup() -> None:
    suite = RobotSuiteProfile("suite_a", task_count=1, policy_horizon=10)

    with pytest.raises(ProfileError, match="duplicate names"):
        _profile(suites=(suite, suite))
    with pytest.raises(ProfileError, match="does not declare suite 'missing'"):
        _profile().suite("missing")


def test_profile_digest_matches_the_existing_canonical_json_identity() -> None:
    profile = _profile()
    same = _profile()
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
    canonical = _profile()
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
            _profile(profile_id="custom_v1"),
            _profile(profile_id="reserved_v1"),
        )


def test_profile_owned_fields_cover_planning_and_execution_policy() -> None:
    assert {
        "camera_height",
        "initial_state_selection",
        "invalid_episode_retries",
        "policy_horizon",
        "prediction_horizon",
        "rollouts_per_task",
        "settling_action",
        "success_metric",
        "task_order_index",
    } <= PROFILE_OWNED_OPTION_KEYS


def test_robocasa_requires_official_task_stream_and_no_settling():
    profile = _profile(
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
