"""Dynamic sampling consumes only the groups retained by rollout eligibility."""

from types import SimpleNamespace

import numpy as np
import pytest
from alphahebe.integrations.apollo.on_policy.rollout.utils import filter_group_data


@pytest.mark.parametrize("interleaved", [False, True])
def test_filter_uses_surviving_group_membership(interleaved):
    ids = ["a", "a", "b", "b"] if not interleaved else ["a", "b", "a", "b"]
    rewards = np.asarray([0, 1, 1, 1] if not interleaved else [0, 1, 1, 1])
    rows = [[{"uid": group}] for group in ids]
    indices = np.arange(4)
    result = filter_group_data(
        batch_list=rows,
        episode_rewards=rewards,
        episode_lengths=indices + 1,
        success={"success_rate": rewards},
        traj_uid=indices,
        tool_callings=indices + 2,
        config=SimpleNamespace(
            data=SimpleNamespace(train_batch_size=3),
            env=SimpleNamespace(rollout=SimpleNamespace(n=2)),
        ),
    )
    expected = np.asarray([0, 1] if not interleaved else [0, 2])
    assert result[0] == [rows[i] for i in expected]
    np.testing.assert_array_equal(result[1], rewards[expected])
    np.testing.assert_array_equal(result[2], indices[expected] + 1)
    np.testing.assert_array_equal(result[3]["success_rate"], rewards[expected])
    np.testing.assert_array_equal(result[4], expected)
    np.testing.assert_array_equal(result[5], indices[expected] + 2)


def test_filter_refuses_partial_groups():
    with pytest.raises(ValueError, match="complete eligible"):
        filter_group_data(
            batch_list=[[{"uid": "a"}]],
            episode_rewards=np.asarray([1]),
            episode_lengths=np.asarray([1]),
            success={"success_rate": np.asarray([1])},
            traj_uid=np.asarray(["t"]),
            tool_callings=np.asarray([0]),
            config=SimpleNamespace(env=SimpleNamespace(rollout=SimpleNamespace(n=2))),
        )
