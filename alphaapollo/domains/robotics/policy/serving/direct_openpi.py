"""Direct VLA diagnostics over the prerequisite's unchanged OpenPI sampler."""

from alphaapollo.domains.robotics.policy.sampling import REQUEST_KEY

from .openpi_batch import OpenPIBatchPolicy


class DirectOpenPIBatchPolicy(OpenPIBatchPolicy):
    """Delegate tensors/RNG advancement; isolate optional coordinate replay here."""

    def __init__(self, policy, *, rng_mode="connection", **options):
        if rng_mode not in {"connection", "episode"}:
            raise ValueError("rng_mode must be connection or episode")
        super().__init__(policy, **options)
        self.rng_mode = rng_mode
        self._replay = None
        if rng_mode == "episode":
            from .openpi_replay import OpenPIReplay

            self._replay = OpenPIReplay(self.initial_rng)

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
