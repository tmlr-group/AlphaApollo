"""Adapt OpenPI's transforms and sampler to the batched serving interface.

The dispatcher owns request collection; OpenPI owns model computation. This
adapter stacks observations, keeps one RNG stream per session and splits the
transformed outputs back into one response per request.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

from .predict import PredictPolicy

_UNSET = object()


@dataclass
class PolicySession:
    rng: Any
    id: str
    index: int = 0


class OpenPIBatchPolicy(PredictPolicy):
    """One loaded JAX OpenPI policy serving several independent sessions."""

    def __init__(
        self,
        policy,
        *,
        max_batch: int,
        checkpoint_sha256: str | None = None,
        fixed_max_batch=_UNSET,
        fixed_batch=_UNSET,
    ):
        if type(max_batch) is not int or max_batch < 1:
            raise ValueError("max_batch must be a positive integer")
        for name, value in (
            ("fixed_max_batch", fixed_max_batch),
            ("fixed_batch", fixed_batch),
        ):
            if value is not _UNSET and type(value) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if fixed_max_batch is not _UNSET and fixed_batch is not _UNSET:
            if fixed_max_batch != fixed_batch:
                raise ValueError("fixed_batch conflicts with fixed_max_batch")
        fixed = fixed_max_batch if fixed_max_batch is not _UNSET else fixed_batch
        fixed = False if fixed is _UNSET else fixed
        self.fixed_batch = fixed
        self.sampler_bucket_policy = "fixed_max_batch" if fixed else "power_of_two"
        if getattr(policy, "_is_pytorch_model", False):
            raise ValueError("Batch sampler requires a JAX OpenPI policy")
        if "noise" in policy._sample_kwargs:
            raise ValueError("Session RNG owns noise; remove noise from sample kwargs")
        self.policy = policy
        self.max_batch = max_batch
        self.checkpoint_sha256 = checkpoint_sha256
        # The harness loader consumed one warmup inference. Every session starts
        # from that RNG state, matching a newly loaded serial harness server.
        self.initial_rng = policy._rng
        self.buckets = [max_batch] if self.fixed_batch else [1]
        while self.buckets[-1] < max_batch:
            self.buckets.append(min(self.buckets[-1] * 2, max_batch))

    def new_session(self) -> PolicySession:
        return PolicySession(self.initial_rng, uuid.uuid4().hex)

    def predict_batch(self, requests):
        """One upstream model call; commit session state only after all outputs succeed."""
        import jax
        import jax.numpy as jnp
        import numpy as np
        from openpi.models.model import Observation

        count = len(requests)
        if not 1 <= count <= self.max_batch:
            raise ValueError("Batch size is outside the configured range")
        if len({session.id for session, _ in requests}) != count:
            raise ValueError("A session can have only one inference in a batch")
        started = time.monotonic()
        inputs, noises, next_rngs = [], [], []
        for session, observation in requests:
            inputs.append(self.policy._input_transform(jax.tree.map(lambda x: x, observation)))
            next_rng, sample_rng = jax.random.split(session.rng)
            next_rngs.append(next_rng)
            noises.append(
                jax.random.normal(
                    sample_rng,
                    (1, self.policy._model.action_horizon, self.policy._model.action_dim),
                )
            )
        size = next(bucket for bucket in self.buckets if bucket >= count)
        padded = inputs + [inputs[-1]] * (size - count)
        inputs = jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs)), *padded)
        noise = jnp.concatenate(noises + [jnp.zeros_like(noises[0])] * (size - count), axis=0)
        actions = np.asarray(
            self.policy._sample_actions(
                jax.random.key(0),
                Observation.from_dict(inputs),
                noise=noise,
                **self.policy._sample_kwargs,
            )
        )
        if actions.shape[0] != size or not np.isfinite(actions).all():
            raise ValueError("Batch sampler returned invalid actions")
        states = np.asarray(inputs["state"])
        outputs = []
        for i, (session, _) in enumerate(requests):
            result = dict(
                self.policy._output_transform({"state": states[i], "actions": actions[i]})
            )
            if self.checkpoint_sha256 is not None:
                result["policy_identity"] = {
                    "checkpoint_sha256": self.checkpoint_sha256,
                    "inference_index": session.index,
                    "session_id": session.id,
                    "sampler_bucket_policy": self.sampler_bucket_policy,
                }
            result["alphaapollo_inference"] = {
                "schema_version": 1,
                "id": str(uuid.uuid4()),
                "producer": "alphaapollo.openpi",
                "boundary": "server_policy_infer",
                "status": "returned",
                "reported_wall_seconds": time.monotonic() - started,
            }
            result["batch_timing"] = {
                "batch_size": count,
                "bucket_size": size,
                "model_seconds": time.monotonic() - started,
            }
            outputs.append(result)
        for (session, _), rng in zip(requests, next_rngs, strict=True):
            session.rng, session.index = rng, session.index + 1
        return outputs
