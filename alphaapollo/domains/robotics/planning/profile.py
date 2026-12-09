# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Immutable semantic authority for robot evaluation profiles.

This module deliberately does not read YAML or packaged resources.  Workflows
load configuration and construct these records; Reasoning owns their semantic
validation, stable digest, and comparison with an explicitly supplied
canonical authority.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

__all__ = [
    "PROFILE_OWNED_OPTION_KEYS",
    "ProfileError",
    "RobotEvaluationProfile",
    "RobotSuiteProfile",
    "evaluation_profile_digest",
    "is_canonical_robot_evaluation_profile",
    "validate_reserved_robot_evaluation_profile",
]


PROFILE_OWNED_OPTION_KEYS = frozenset(
    {
        "camera_height",
        "camera_width",
        "initial_state_selection",
        "task_stream_start",
        "episode_timeout_s",
        "episode_timeout_excludes_model_calls",
        "invalid_episode_retries",
        "max_episode_steps",
        "numpy_seed",
        "policy_horizon",
        "prediction_horizon",
        "replan_steps",
        "rollouts_per_task",
        "seed",
        "settling_action",
        "settling_steps",
        "simulator_seed",
        "simulator_seed_scope",
        "success_metric",
        "task_order_index",
    }
)


class ProfileError(ValueError):
    """A robot evaluation Profile is malformed or contradicts its authority."""


def _require_non_empty_string(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProfileError(f"{where} must be a non-empty string")
    return value


def _require_identifier(value: object, where: str) -> str:
    value = _require_non_empty_string(value, where)
    if not value.replace("_", "").replace("-", "").isalnum():
        raise ProfileError(f"{where} must contain only letters, numbers, '_' or '-', got {value!r}")
    return value


def _require_positive_int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ProfileError(f"{where} must be a positive int")
    return value


def _require_non_negative_int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ProfileError(f"{where} must be a non-negative int")
    return value


@dataclass(frozen=True, slots=True)
class RobotSuiteProfile:
    """One benchmark Suite's immutable coverage and policy budget."""

    name: str
    task_count: int
    policy_horizon: int
    formal_score: bool = True

    def __post_init__(self) -> None:
        _require_identifier(self.name, "evaluation_profile.suites[].name")
        _require_positive_int(self.task_count, "evaluation_profile.suites[].task_count")
        _require_positive_int(
            self.policy_horizon,
            "evaluation_profile.suites[].policy_horizon",
        )
        if not isinstance(self.formal_score, bool):
            raise ProfileError("evaluation_profile.suites[].formal_score must be a bool")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "task_count": self.task_count,
            "policy_horizon": self.policy_horizon,
            "formal_score": self.formal_score,
        }


@dataclass(frozen=True, slots=True)
class RobotEvaluationProfile:
    """Complete benchmark semantics consumed by robot evaluation."""

    profile_id: str
    authority_revision: str
    benchmark: str
    benchmark_revision: str
    rollouts_per_task: int
    numpy_seed: int | None
    simulator_seed: int
    simulator_seed_scope: str
    camera_height: int
    camera_width: int
    settling_action: tuple[float, ...]
    settling_steps: int
    prediction_horizon: int
    replan_steps: int
    invalid_episode_retries: int
    initial_state_selection: str
    suites: tuple[RobotSuiteProfile, ...]
    success_metric: str
    task_order_index: int = 0
    task_stream_start: int = 0
    episode_timeout_s: int | None = None
    #: Do not charge model-call time reported by the agent to episode_timeout_s.
    episode_timeout_excludes_model_calls: bool = False

    def __post_init__(self) -> None:
        self._validate_core_fields()
        self._validate_and_normalize_settling()
        self._validate_scheduling_rules()
        self._validate_benchmark_constraints()
        self._validate_and_normalize_suites()

    def _validate_core_fields(self) -> None:
        _require_identifier(self.profile_id, "evaluation_profile.profile_id")
        _require_non_negative_int(self.task_stream_start, "evaluation_profile.task_stream_start")
        if self.episode_timeout_s is not None:
            _require_positive_int(self.episode_timeout_s, "evaluation_profile.episode_timeout_s")
        if not isinstance(self.episode_timeout_excludes_model_calls, bool):
            raise ProfileError(
                "evaluation_profile.episode_timeout_excludes_model_calls must be a bool"
            )
        if self.episode_timeout_excludes_model_calls and self.episode_timeout_s is None:
            raise ProfileError(
                "evaluation_profile.episode_timeout_excludes_model_calls requires episode_timeout_s"
            )
        _require_non_empty_string(
            self.authority_revision,
            "evaluation_profile.authority_revision",
        )
        _require_identifier(self.benchmark, "evaluation_profile.benchmark")
        _require_non_empty_string(
            self.benchmark_revision,
            "evaluation_profile.benchmark_revision",
        )
        _require_non_negative_int(
            self.task_order_index,
            "evaluation_profile.task_order_index",
        )
        _require_positive_int(
            self.rollouts_per_task,
            "evaluation_profile.rollouts_per_task",
        )
        if self.task_stream_start and (
            self.benchmark not in {"libero", "liberopro"}
            or self.initial_state_selection != "task_stream"
            or self.task_stream_start >= self.rollouts_per_task
            or self.task_stream_start >= 50
        ):
            raise ProfileError(
                "task_stream_start requires a LIBERO task stream and must precede rollouts_per_task"
            )
        if self.numpy_seed is not None:
            _require_non_negative_int(self.numpy_seed, "evaluation_profile.numpy_seed")
        for name in ("simulator_seed", "invalid_episode_retries"):
            _require_non_negative_int(getattr(self, name), f"evaluation_profile.{name}")
        if self.simulator_seed_scope not in {"task_environment", "episode"}:
            raise ProfileError(
                "evaluation_profile.simulator_seed_scope must be 'task_environment' or 'episode'"
            )
        for name in (
            "camera_height",
            "camera_width",
            "prediction_horizon",
            "replan_steps",
        ):
            _require_positive_int(getattr(self, name), f"evaluation_profile.{name}")

    def _validate_and_normalize_settling(self) -> None:
        if self.benchmark in {"robocasa", "robodojo", "robopaint", "vlabench"}:
            if type(self.settling_steps) is not int or self.settling_steps != 0:
                raise ProfileError(f"{self.benchmark} requires settling_steps=0")
        else:
            _require_positive_int(self.settling_steps, "evaluation_profile.settling_steps")

        try:
            action = tuple(self.settling_action)
        except TypeError as exc:
            raise ProfileError(
                "evaluation_profile.settling_action must be a sequence of numbers"
            ) from exc
        if not action:
            # The width is the benchmark's embodiment, not the Profile's:
            # LIBERO settles with seven values, RoboCasa's PandaOmron with
            # twelve, and each backend refuses a settling action of its own
            # controller's dimension — at execute time, so a wrong-width
            # profile surfaces as per-episode protocol-invalid evidence
            # rather than a load-time error.
            raise ProfileError("evaluation_profile.settling_action must not be empty")
        normalized_action: list[float] = []
        for index, value in enumerate(action):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ProfileError(f"evaluation_profile.settling_action[{index}] must be numeric")
            number = float(value)
            if not math.isfinite(number):
                raise ProfileError(f"evaluation_profile.settling_action[{index}] must be finite")
            normalized_action.append(number)
        object.__setattr__(self, "settling_action", tuple(normalized_action))

    def _validate_scheduling_rules(self) -> None:
        if self.replan_steps > self.prediction_horizon:
            raise ProfileError("evaluation_profile.replan_steps cannot exceed prediction_horizon")
        if self.initial_state_selection not in {
            "rollout_index",
            "rollout_index_mod_available",
            "task_stream",
        }:
            raise ProfileError("evaluation_profile.initial_state_selection is unsupported")
        task_stream_benchmarks = {"libero", "liberopro", "robocasa"}
        if (
            self.initial_state_selection == "task_stream"
            and self.benchmark not in task_stream_benchmarks
        ):
            raise ProfileError("task_stream is available only for OpenPI robotics benchmarks")
        if self.benchmark == "robocasa" and (
            self.initial_state_selection != "task_stream"
            or self.simulator_seed_scope != "task_environment"
            or self.invalid_episode_retries != 0
        ):
            raise ProfileError(
                "robocasa requires task_stream, task_environment seeds and no "
                "episode retries; "
                "regenerate legacy prepared scenarios as task rows"
            )
        if self.initial_state_selection == "task_stream" and (
            self.simulator_seed_scope != "task_environment" or self.invalid_episode_retries != 0
        ):
            raise ProfileError(
                "task_stream requires simulator_seed_scope='task_environment' and "
                "invalid_episode_retries=0"
            )
        if self.success_metric != "backend_task_success":
            raise ProfileError("evaluation_profile.success_metric must be 'backend_task_success'")

    def _validate_benchmark_constraints(self) -> None:
        if self.benchmark == "vlabench" and (
            self.initial_state_selection != "rollout_index"
            or self.simulator_seed_scope != "episode"
            or self.rollouts_per_task != 50
            or self.invalid_episode_retries != 0
            or self.prediction_horizon != 50
            or self.replan_steps != 5
        ):
            raise ProfileError(
                "VLABench requires 50 configured episodes, rollout_index, episode scope, "
                "50-action predictions, five-step replanning and no retries"
            )
        memory_comparison = self.profile_id == "robodojo_harness_memory60_v1"
        official_robodojo = self.profile_id == "robodojo_official_v1"
        # The Fast cases, and the diagnostic official-client loop over the Fast
        # tasks' complete official streams.
        official_loop = self.profile_id == "robodojo_fast5x50_officialloop_v1"
        fast_robodojo = self.profile_id == "robodojo_fast10_v1"
        fast50_robodojo = self.profile_id == "robodojo_fast50_v1"
        fast100_robodojo = self.profile_id == "robodojo_fast100_v1"
        # The representative subset reaches any official case by its rollout slot
        # (0-49, so also the random variants) with the Fast decoding and clock,
        # plus an official-loop (replan_steps=50) Direct VLA control on the same cells.
        rep_robodojo = self.profile_id == "robodojo_rep_v1"
        rep_official_loop = self.profile_id == "robodojo_rep_officialloop_v1"
        if (fast_robodojo or fast50_robodojo or fast100_robodojo or official_loop) and (
            self.simulator_seed != 1
            or self.replan_steps != (50 if official_loop else 10)
            or self.episode_timeout_s not in (None, 6000)
        ):
            raise ProfileError(
                "The RoboDojo Fast subset uses layout group 1, ten-step replanning "
                "(50 for its diagnostic official loop) and, when set, the 6000 s "
                "episode clock"
            )
        if (rep_robodojo or rep_official_loop) and (
            self.simulator_seed != 1
            or self.replan_steps != (50 if rep_official_loop else 10)
            or self.episode_timeout_s not in (None, 6000)
        ):
            raise ProfileError(
                "The RoboDojo representative subset uses layout group 1, ten-step replanning "
                "(50 for its official-loop Direct VLA control) and, when set, the 6000 s "
                "episode clock"
            )
        if self.benchmark == "robodojo" and (
            self.initial_state_selection != "rollout_index"
            or self.simulator_seed_scope != "episode"
            or self.simulator_seed not in (0, 1, 2)
            or self.invalid_episode_retries != 0
            or self.rollouts_per_task
            != (
                50
                if official_robodojo or official_loop or rep_robodojo or rep_official_loop
                else 20
                if fast100_robodojo
                else 15
                if memory_comparison
                else 10
                if fast50_robodojo
                else 2
                if fast_robodojo
                else 6
            )
            or self.prediction_horizon != 50
            or (
                self.replan_steps != 50
                if memory_comparison or official_robodojo or official_loop or rep_official_loop
                else self.replan_steps > 15
            )
            or (memory_comparison and self.simulator_seed != 0)
        ):
            raise ProfileError(
                "RoboDojo requires six panel cases (two for fast10, ten for fast50, "
                "fifty rollout slots for the representative subset) and "
                "replan_steps<=15, or Memory comparison with 15 cases, or official "
                "50 cases (also the Fast official-loop diagnostic); the latter "
                "require replan_steps=50. Episode layout group, "
                "50-action chunks and no retries are required"
            )

    def _validate_and_normalize_suites(self) -> None:
        try:
            suites = tuple(self.suites)
        except TypeError as exc:
            raise ProfileError(
                "evaluation_profile.suites must contain RobotSuiteProfile values"
            ) from exc
        if not suites or any(not isinstance(item, RobotSuiteProfile) for item in suites):
            raise ProfileError("evaluation_profile.suites must contain RobotSuiteProfile values")
        names = [suite.name for suite in suites]
        if len(set(names)) != len(names):
            raise ProfileError("evaluation_profile.suites contains duplicate names")
        object.__setattr__(self, "suites", suites)

    @property
    def suite_names(self) -> tuple[str, ...]:
        return tuple(suite.name for suite in self.suites)

    @property
    def formal_suite_names(self) -> tuple[str, ...]:
        return tuple(suite.name for suite in self.suites if suite.formal_score)

    def suite(self, name: str) -> RobotSuiteProfile:
        for suite in self.suites:
            if suite.name == name:
                return suite
        raise ProfileError(
            f"evaluation profile {self.profile_id!r} does not declare suite {name!r}"
        )

    def to_dict(self) -> dict[str, object]:
        """Return every result-affecting Profile field as plain JSON data."""

        value = {
            "profile_id": self.profile_id,
            "authority_revision": self.authority_revision,
            "benchmark": self.benchmark,
            "benchmark_revision": self.benchmark_revision,
            "task_order_index": self.task_order_index,
            "rollouts_per_task": self.rollouts_per_task,
            "numpy_seed": self.numpy_seed,
            "simulator_seed": self.simulator_seed,
            "simulator_seed_scope": self.simulator_seed_scope,
            "camera_height": self.camera_height,
            "camera_width": self.camera_width,
            "settling_action": list(self.settling_action),
            "settling_steps": self.settling_steps,
            "prediction_horizon": self.prediction_horizon,
            "replan_steps": self.replan_steps,
            "invalid_episode_retries": self.invalid_episode_retries,
            "initial_state_selection": self.initial_state_selection,
            "suites": [suite.to_dict() for suite in self.suites],
            "success_metric": self.success_metric,
        }
        # Preserve the identity of the existing zero-based protocol.
        if self.task_stream_start:
            value["task_stream_start"] = self.task_stream_start
        if self.episode_timeout_s is not None:
            value["episode_timeout_s"] = self.episode_timeout_s
        if self.episode_timeout_excludes_model_calls:
            value["episode_timeout_excludes_model_calls"] = True
        return value


def evaluation_profile_digest(profile: RobotEvaluationProfile) -> str:
    """Return the full stable SHA-256 identity of benchmark semantics."""

    if not isinstance(profile, RobotEvaluationProfile):
        raise TypeError("profile must be a RobotEvaluationProfile")
    encoded = json.dumps(
        profile.to_dict(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def is_canonical_robot_evaluation_profile(
    profile: RobotEvaluationProfile,
    canonical: RobotEvaluationProfile | None,
) -> bool:
    """Return whether ``profile`` exactly matches the supplied authority.

    ``canonical=None`` means the Profile ID is not reserved.  The caller owns
    loading the authority; this function owns only the semantic comparison.
    """

    if not isinstance(profile, RobotEvaluationProfile):
        raise TypeError("profile must be a RobotEvaluationProfile")
    if canonical is None:
        return False
    if not isinstance(canonical, RobotEvaluationProfile):
        raise TypeError("canonical must be a RobotEvaluationProfile or None")
    return profile == canonical


def validate_reserved_robot_evaluation_profile(
    profile: RobotEvaluationProfile,
    canonical: RobotEvaluationProfile | None,
) -> None:
    """Refuse changed content for an explicitly supplied reserved authority."""

    if not isinstance(profile, RobotEvaluationProfile):
        raise TypeError("profile must be a RobotEvaluationProfile")
    if canonical is None:
        return
    if not isinstance(canonical, RobotEvaluationProfile):
        raise TypeError("canonical must be a RobotEvaluationProfile or None")
    if profile.profile_id != canonical.profile_id:
        raise ProfileError(
            f"canonical profile_id {canonical.profile_id!r} does not match "
            f"evaluation_profile.profile_id {profile.profile_id!r}"
        )
    if profile == canonical:
        return
    raise ProfileError(
        f"evaluation_profile.profile_id {profile.profile_id!r} is reserved for the packaged "
        "Profile, but the composed content differs from that canonical authority; use a "
        "distinct profile_id for a custom diagnostic profile"
    )
