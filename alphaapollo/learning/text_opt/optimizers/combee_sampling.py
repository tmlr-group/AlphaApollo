"""Adaptive, deterministic GEPA feedback sampling for ComBEE."""

from __future__ import annotations

import hashlib
import random
from typing import Any

from alphaapollo.learning.text_opt.optimizers.combee_controller import (
    ComBEEBatchController,
)


class AdaptiveFeedbackBatchSampler:
    """Select unique feedback records using the controller's current batch size."""

    def __init__(self, controller: ComBEEBatchController, *, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("adaptive feedback sampler seed must be an integer")
        self._controller = controller
        self._seed = seed
        self._iteration: int | None = None
        self._calls_in_iteration = 0

    def next_minibatch_ids(self, loader: Any, state: Any) -> list[Any]:
        all_ids = list(loader.all_ids())
        if not all_ids:
            raise ValueError("cannot sample feedback from an empty GEPA loader")
        iteration = int(state.i)
        if iteration == self._iteration:
            self._calls_in_iteration += 1
        else:
            self._iteration = iteration
            self._calls_in_iteration = 0
        size = self._controller.next_batch_size(available_examples=len(all_ids))
        order = list(all_ids)
        seed_material = f"{self._seed}:{iteration}".encode()
        epoch_seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big")
        random.Random(epoch_seed).shuffle(order)
        offset = (self._calls_in_iteration * size) % len(order)
        rotated = order[offset:] + order[:offset]
        # Never pad by duplicating a record: every returned id is independently
        # evaluated, and a dataset smaller than the request simply caps the batch.
        return rotated[:size]


__all__ = ["AdaptiveFeedbackBatchSampler"]
