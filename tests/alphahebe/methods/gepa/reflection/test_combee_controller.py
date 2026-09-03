"""Dynamic ComBEE controller and independent feedback sampler tests."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphahebe.methods.gepa.reflection.controller import (
    BatchControllerConfig,
    BatchTimingObservation,
    ComBEEBatchController,
)
from alphahebe.methods.gepa.reflection.sampling import (
    AdaptiveFeedbackBatchSampler,
)
from alphahebe.prompt_search.compute import ComputeBudget, ComputeMeter


def _meter(**kwargs) -> ComputeMeter:  # noqa: ANN003
    return ComputeMeter(
        ComputeBudget(
            task_calls=kwargs.get("task_calls", 1_000),
            verify_calls=kwargs.get("verify_calls", 1_000),
            reflection_calls=kwargs.get("reflection_calls", 1_000),
            wall_time_s=kwargs.get("wall_time_s", 1_000),
        )
    )


def _observation(size: int, delay: float) -> BatchTimingObservation:
    return BatchTimingObservation(
        batch_size=size,
        trainset_size=64,
        queue_s=0.01,
        map_makespan_s=delay - 0.2,
        aggregate_service_s=delay * 2,
        reduce_s=0.2,
        observed_concurrency=2,
        transport_mode="client_concurrent",
    )


def test_controller_profiles_candidates_then_selects_paper_plateau() -> None:
    controller = ComBEEBatchController(
        BatchControllerConfig(mode="adaptive", candidate_sizes=(4, 9, 16)),
        backend_identity="backend-a",
        meter=_meter(),
    )

    assert controller.next_batch_size(available_examples=64) == 4
    controller.observe(_observation(4, 8.0))
    assert controller.next_batch_size(available_examples=64) == 9
    controller.observe(_observation(9, 4.0))
    assert controller.next_batch_size(available_examples=64) == 16
    controller.observe(_observation(16, 3.0))

    snapshot = controller.snapshot()
    assert snapshot["fit"]["alpha"] > 0
    assert snapshot["selected_size"] == 16
    assert snapshot["fit"]["plateau_batch_size"] == pytest.approx(18.3229162693)
    assert controller.next_batch_size(available_examples=64) == snapshot["selected_size"]
    assert snapshot["source"]["plateau_fraction"] == pytest.approx(0.016)


def test_adaptive_controller_rejects_sequential_or_nonoverlapping_timing() -> None:
    controller = ComBEEBatchController(
        BatchControllerConfig(mode="adaptive", candidate_sizes=(4, 9)),
        backend_identity="backend-a",
        meter=_meter(),
    )
    sequential = _observation(4, 2.0)
    with pytest.raises(RuntimeError, match="concurrent transport"):
        controller.observe(replace(sequential, transport_mode="sequential"))
    with pytest.raises(RuntimeError, match="no overlapping"):
        controller.observe(replace(sequential, observed_concurrency=1))


def test_adaptive_controller_rejects_fallback_only_candidate_sizes() -> None:
    with pytest.raises(ValueError, match="at least 4"):
        BatchControllerConfig(mode="adaptive", candidate_sizes=(1, 4))


def test_fixed_controller_reduces_batch_to_remaining_hard_budget() -> None:
    controller = ComBEEBatchController(
        BatchControllerConfig(mode="fixed", fixed_size=16),
        backend_identity="backend-a",
        meter=_meter(task_calls=12, verify_calls=10, reflection_calls=4),
    )

    # Parent + child evaluation require two task/verifier calls per record.
    assert controller.next_batch_size(available_examples=100) == 5


def test_controller_state_resumes_and_backend_mismatch_fails_closed(tmp_path) -> None:
    state = tmp_path / "controller.json"
    config = BatchControllerConfig(mode="adaptive", candidate_sizes=(4, 9))
    first = ComBEEBatchController(
        config,
        backend_identity="backend-a",
        meter=_meter(),
        state_path=state,
    )
    first.observe(_observation(4, 3.0))
    first.record_failure(
        batch_size=9,
        trainset_size=64,
        phase="reduce",
        transport_mode="client_concurrent",
        error_type="TimeoutError",
    )

    resumed = ComBEEBatchController(
        config,
        backend_identity="backend-a",
        meter=_meter(),
        state_path=state,
        resume=True,
    )
    assert resumed.snapshot()["observations"] == first.snapshot()["observations"]
    failure = resumed.snapshot()["failed_attempts"][0]
    assert failure["success"] is False
    assert failure["phase"] == "reduce"
    assert failure["reduce_s"] == "UNKNOWN"
    with pytest.raises(ValueError, match="identity"):
        ComBEEBatchController(
            config,
            backend_identity="backend-b",
            meter=_meter(),
            state_path=state,
            resume=True,
        )


def test_controller_resume_revalidates_persisted_observations(tmp_path) -> None:
    state = tmp_path / "controller.json"
    config = BatchControllerConfig(mode="adaptive", candidate_sizes=(4, 9))
    controller = ComBEEBatchController(
        config,
        backend_identity="backend-a",
        meter=_meter(),
        state_path=state,
    )
    controller.observe(_observation(4, 3.0))
    payload = json.loads(state.read_text(encoding="utf-8"))
    payload["observations"][0]["observed_concurrency"] = 1
    state.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(RuntimeError, match="no overlapping"):
        ComBEEBatchController(
            config,
            backend_identity="backend-a",
            meter=_meter(),
            state_path=state,
            resume=True,
        )


class _Loader:
    def __init__(self, count: int) -> None:
        self._ids = list(range(count))

    def all_ids(self):  # noqa: ANN201
        return list(self._ids)


def test_sampler_changes_independent_record_count_and_advances_within_iteration() -> None:
    controller = ComBEEBatchController(
        BatchControllerConfig(mode="fixed", fixed_size=4),
        backend_identity="backend-a",
        meter=_meter(),
    )
    sampler = AdaptiveFeedbackBatchSampler(controller, seed=17)
    state = SimpleNamespace(i=3)

    first = sampler.next_minibatch_ids(_Loader(10), state)
    second = sampler.next_minibatch_ids(_Loader(10), state)

    assert len(first) == len(set(first)) == 4
    assert len(second) == len(set(second)) == 4
    assert first != second


def test_fixed_sampler_caps_to_small_dataset_without_duplication() -> None:
    controller = ComBEEBatchController(
        BatchControllerConfig(mode="fixed", fixed_size=9),
        backend_identity="backend-a",
        meter=_meter(),
    )
    result = AdaptiveFeedbackBatchSampler(controller, seed=0).next_minibatch_ids(
        _Loader(3),
        SimpleNamespace(i=0),
    )
    assert len(result) == len(set(result)) == 3
