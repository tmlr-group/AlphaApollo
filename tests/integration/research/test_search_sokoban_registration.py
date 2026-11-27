"""CPU-only contracts for the verl-agent Search and Sokoban ports."""

from __future__ import annotations

import random

import numpy as np

from alphaapollo.tool_execution.environments.sokoban import sokoban_projection
from alphaapollo.tool_execution.environments.sokoban.environment import SokobanWorker


def test_sokoban_projection_requires_one_exact_move_and_think_block():
    actions, valids = sokoban_projection(
        [
            "<think>move up</think><action>up</action>",
            "<action>left</action>",
            "<think>bad</think><action>up or right</action>",
        ]
    )
    assert actions == [1, 3, 0]
    assert valids == [1, 0, 0]

    actions, combined, format_valid, env_valid = sokoban_projection(
        ["<action>left</action>", "<think>try</think><action>diagonal</action>"],
        return_validity_details=True,
    )
    assert actions == [3, 0]
    assert combined == [0, 0]
    assert format_valid == [0, 1]
    assert env_valid == [1, 0]


def test_sokoban_worker_seeds_legacy_room_generator():
    class FakeEnv:
        def seed(self, seed):
            self.seed_value = seed

        def reset(self):
            value = np.random.randint(0, 1000) + random.randint(0, 1000)
            self.room_state = np.asarray([[value]])
            self.room_fixed = np.asarray([[0]])

    worker = object.__new__(SokobanWorker)
    worker.env = FakeEnv()
    worker.mode = "state"

    first, _ = worker.reset(123)
    second, _ = worker.reset(123)

    np.testing.assert_array_equal(first, second)
    assert worker.env.seed_value == 123


def test_sokoban_worker_reports_state_preserving_move_as_ineffective():
    class FakeEnv:
        num_boxes = 1
        boxes_on_target = 0
        room_fixed = np.asarray([[0, 0], [0, 0]])
        room_state = np.asarray([[5, 0], [0, 0]])

        def step(self, action):
            assert action == 1
            return None, -0.1, False, {}

    worker = object.__new__(SokobanWorker)
    worker.env = FakeEnv()
    worker.mode = "state"

    _, _, _, info = worker.step(1)

    assert info["action_is_effective"] is False
