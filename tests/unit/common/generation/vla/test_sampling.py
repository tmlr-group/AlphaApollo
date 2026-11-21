"""Episode keys survive worker splits without changing the legacy transport."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import pytest

from alphaapollo.domains.robotics.policy.sampling import episode_sampling, infer_with_sampling

METADATA = {"alphaapollo": {"sampling": "episode_v1"}}


class Echo:
    def infer(self, inputs):
        return inputs


def collect(rollout, count=2, task="dataset:task", seed=7):
    with episode_sampling(suite="suite", task_uid=task, rollout_index=rollout, seed=seed):
        return [
            infer_with_sampling(Echo(), {}, METADATA)["alphaapollo_sampling"] for _ in range(count)
        ]


def test_worker_partition_and_prior_call_count_do_not_change_episode_draws():
    serial = [collect(i, i + 1) for i in range(4)]
    parallel = {i: collect(i, i + 1) for i in (2, 3, 0, 1)}
    assert all(serial[i] == parallel[i] for i in range(4))
    assert len({rows[0]["key"] for rows in serial}) == 4
    assert collect(0, task="another:dataset")[0]["key"] != serial[0][0]["key"]
    assert collect(0, seed=8)[0]["key"] != serial[0][0]["key"]


def test_context_is_copied_to_policy_thread_and_is_cleared_after_failure():
    with (
        pytest.raises(RuntimeError),
        episode_sampling(suite="suite", task_uid="task", rollout_index=0, seed=7),
    ):
        with ThreadPoolExecutor(1) as executor:
            result = executor.submit(
                copy_context().run, infer_with_sampling, Echo(), {}, METADATA
            ).result()
        assert result["alphaapollo_sampling"]["index"] == 0
        assert infer_with_sampling(Echo(), {}, METADATA)["alphaapollo_sampling"]["index"] == 1
        raise RuntimeError("episode failed")
    with pytest.raises(ValueError, match="context"):
        infer_with_sampling(Echo(), {}, METADATA)


def test_legacy_inputs_are_unchanged_and_bad_receipts_are_rejected():
    inputs = {"state": [1]}
    assert infer_with_sampling(Echo(), inputs, {}) is inputs
    with pytest.raises(ValueError, match="Unsupported"):
        infer_with_sampling(Echo(), inputs, {"alphaapollo": {"sampling": "future"}})

    class MissingReceipt:
        def infer(self, inputs):
            return {}

    with episode_sampling(suite="suite", task_uid="task", rollout_index=0, seed=7):
        with pytest.raises(ValueError, match="receipt"):
            infer_with_sampling(MissingReceipt(), inputs, METADATA)
        assert infer_with_sampling(Echo(), inputs, METADATA)["alphaapollo_sampling"]["index"] == 0
