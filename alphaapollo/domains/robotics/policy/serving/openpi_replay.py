"""Replay episode-coordinate RNG through the regular OpenPI sampler."""

import re
from dataclasses import replace

from alphaapollo.domains.robotics.policy.sampling import PROTOCOL, REQUEST_KEY


class OpenPIReplay:
    def __init__(self, initial_rng):
        self.initial_rng = initial_rng

    def predict_batch(self, requests, predict):
        prepared, receipts = [], []
        for session, observation in requests:
            observation = dict(observation)
            receipt = observation.pop(REQUEST_KEY, None)
            rng = self._episode_rng(receipt)
            prepared.append((replace(session, rng=rng), observation))
            receipts.append(receipt)

        # Temporary sessions keep a failed transform/model call from advancing
        # the caller's stream. Both modes use the regular tensor batch operation.
        outputs = predict(prepared)
        for output, receipt in zip(outputs, receipts, strict=True):
            output[REQUEST_KEY] = dict(receipt)
        for (session, _), (completed, _) in zip(requests, prepared, strict=True):
            session.rng, session.index = completed.rng, completed.index
        return outputs

    def _episode_rng(self, receipt):
        import jax

        if (
            not isinstance(receipt, dict)
            or set(receipt) != {"protocol", "key", "index"}
            or receipt["protocol"] != PROTOCOL
            or not isinstance(receipt["key"], str)
            or re.fullmatch(r"[0-9a-f]{64}", receipt["key"]) is None
            or type(receipt["index"]) is not int
            or not 0 <= receipt["index"] < 2**32
        ):
            raise ValueError("episode_v1 requires valid episode key and inference index")
        rng = self.initial_rng
        for word in range(0, 64, 8):
            rng = jax.random.fold_in(rng, int(receipt["key"][word : word + 8], 16))
        return jax.random.fold_in(rng, receipt["index"])
