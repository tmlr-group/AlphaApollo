"""Direct VLA diagnostics over the prerequisite's unchanged OpenPI sampler."""

import re
from dataclasses import replace

from alphaapollo.domains.robotics.policy.sampling import PROTOCOL, REQUEST_KEY

from .openpi_batch import OpenPIBatchPolicy


class OpenPIReplay:
    """Replay episode-coordinate RNG through the regular OpenPI sampler."""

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


class DirectOpenPIBatchPolicy(OpenPIBatchPolicy):
    """Delegate tensors/RNG advancement; isolate optional coordinate replay here."""

    def __init__(self, policy, *, rng_mode="connection", **options):
        if rng_mode not in {"connection", "episode"}:
            raise ValueError("rng_mode must be connection or episode")
        super().__init__(policy, **options)
        self.rng_mode = rng_mode
        self._replay = OpenPIReplay(self.initial_rng) if rng_mode == "episode" else None

    def predict_batch(self, requests):
        if self._replay is not None:
            return self._replay.predict_batch(requests, self._predict_batch)
        return self._predict_batch(requests)

    def _predict_batch(self, requests):
        prepared = []
        for session, observation in requests:
            observation = dict(observation)
            if observation.pop(REQUEST_KEY, None) is not None:
                raise ValueError("Episode sampling requested from a connection RNG policy")
            prepared.append((session, observation))
        outputs = super().predict_batch(prepared)
        for result in outputs:
            # Preserve the established Direct trace shape; inference timing is
            # already carried by the common alphaapollo_inference receipt.
            result["batch_timing"] = {
                key: result["batch_timing"][key] for key in ("batch_size", "bucket_size")
            }
        return outputs
