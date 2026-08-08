"""Contract tests for the Learning benchmark -> #159 Env adapter."""

from __future__ import annotations

import numpy as np
import pytest

from alphaapollo.learning.on_policy.rollout.temporary_environment_batch_adapter import (
    TemporaryEnvironmentBatchAdapter,
)


class _VectorEnvironment:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _Manager:
    def __init__(self) -> None:
        self.envs = _VectorEnvironment()
        self.actions: list[str] = []

    def reset(self, kwargs):  # noqa: ANN001
        assert kwargs == [{"question": "visible", "ground_truth": "hidden"}]
        return (
            {"text": ["benchmark prompt"], "image": None, "anchor": ["visible"]},
            [{"data_source": "search", "ground_truth": "hidden"}],
        )

    def step(self, actions):  # noqa: ANN001
        self.actions.extend(actions)
        return (
            {"text": ["next observation"], "image": None, "anchor": ["next"]},
            np.asarray([0.75]),
            np.asarray([True]),
            [{"won": False, "is_action_valid": np.asarray(1), "answer": "hidden"}],
        )

    def close(self) -> None:
        self.envs.close()


def _adapter() -> tuple[TemporaryEnvironmentBatchAdapter, _Manager]:
    manager = _Manager()
    return (
        TemporaryEnvironmentBatchAdapter(
            manager,
            reset_kwargs=[{"question": "visible", "ground_truth": "hidden"}],
        ),
        manager,
    )


def test_adapter_maps_batch_of_one_to_canonical_env_contract() -> None:
    adapter, manager = _adapter()

    initial, metadata = adapter.init("system", "caller placeholder")
    result = adapter.step("<search>query</search>")

    assert initial == "benchmark prompt"
    assert metadata == {"data_source": "search"}
    assert manager.actions == ["<search>query</search>"]
    assert result["observations"] == "next observation"
    assert result["reward"] == 0.75
    assert result["done"] is True
    assert result["metadata"]["won"] is False
    assert result["metadata"]["benchmark_reward"] == 0.75
    assert "answer" not in result["metadata"]


def test_adapter_close_is_idempotent() -> None:
    adapter, manager = _adapter()
    adapter.init("system", "prompt")

    adapter.close()
    adapter.close()

    assert manager.envs.closed is True


def test_adapter_rejects_vector_batches() -> None:
    class TwoSlotManager(_Manager):
        def reset(self, kwargs):  # noqa: ANN001
            return {"text": ["one", "two"]}, [{}, {}]

    adapter = TemporaryEnvironmentBatchAdapter(TwoSlotManager())

    with pytest.raises(ValueError, match="batch size 1"):
        adapter.init("system", "prompt")


def test_adapter_requires_init_before_step() -> None:
    adapter, _ = _adapter()

    with pytest.raises(RuntimeError, match="initialized"):
        adapter.step("action")
