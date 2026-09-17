"""One JAX pi05_libero model call for independently prepared requests.

This adapter uses Policy's private transform/sample contract at OpenPI
15a9616a00943ada6c20a0f158e3adb39df2ccac. The service verifies that source before
loading the policy. Session owners hold RNG keys; this object never advances
the policy's shared RNG or owns a request queue.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Prepared:
    """Process-local transformed inputs, this sample key and the next session key."""

    inputs: dict[str, Any]
    rng: Any
    key: Any


class Batch:
    """Reuse one verified JAX policy with request-independent diffusion noise."""

    def __init__(self, policy: Any) -> None:
        if getattr(policy, "_is_pytorch_model", None) is not False:
            raise ValueError("Batch requires the pinned JAX pi05_libero policy, not PyTorch")
        model = getattr(policy, "_model", None)
        if (
            getattr(model, "pi05", None) is not True
            or getattr(model, "deterministic", None) is not True
            or getattr(model, "action_horizon", None) != 10
            or getattr(model, "action_dim", None) != 32
            or type(getattr(model, "max_token_len", None)) is not int
            or model.max_token_len < 1
        ):
            raise ValueError(
                "Batch requires deterministic pi05_libero with horizon 10 and model dim 32"
            )
        for name in ("_input_transform", "_output_transform", "_sample_actions"):
            if not callable(getattr(policy, name, None)):
                raise ValueError(f"Unsupported pinned Policy contract: missing {name}")
        options = getattr(policy, "_sample_kwargs", None)
        if not isinstance(options, dict) or set(options) - {"num_steps"}:
            raise ValueError("Batch supports only the pinned sampler's num_steps option")
        if "num_steps" in options and (
            type(options["num_steps"]) is not int or options["num_steps"] < 1
        ):
            raise ValueError("num_steps must be a positive integer")

        import jax
        import jax.numpy as jnp
        from openpi.models.model import Observation

        self.policy = policy
        self.jax = jax
        self.jnp = jnp
        self.observation = Observation
        self.options = dict(options)

    def prepare(self, obs: Mapping[str, Any], key: Any = None) -> Prepared:
        """Copy/transform one request and split its session RNG in scalar order."""
        if not isinstance(obs, Mapping):
            raise ValueError("Observation must be a mapping")
        inputs = self.policy._input_transform(copy.deepcopy(dict(obs)))
        fields = {"state", "image", "image_mask", "tokenized_prompt", "tokenized_prompt_mask"}
        if not isinstance(inputs, dict) or set(inputs) != fields:
            raise ValueError(
                "Transformed pi05_libero inputs must contain exactly the canonical fields"
            )
        cameras = {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"}
        if any(
            not isinstance(inputs[name], dict) or set(inputs[name]) != cameras
            for name in ("image", "image_mask")
        ):
            raise ValueError("Transformed images and masks must contain the three pi05 cameras")
        inputs = self.jax.tree.map(self.jnp.asarray, inputs)
        state = np.asarray(inputs["state"])
        if (
            state.shape != (32,)
            or not np.issubdtype(state.dtype, np.floating)
            or not np.isfinite(state).all()
        ):
            raise ValueError("Transformed state must contain 32 finite floating values")
        for name in cameras:
            image = np.asarray(inputs["image"][name])
            mask = np.asarray(inputs["image_mask"][name])
            if (
                image.shape != (224, 224, 3)
                or not (image.dtype == np.uint8 or np.issubdtype(image.dtype, np.floating))
                or not np.isfinite(image).all()
            ):
                raise ValueError(
                    "Transformed images must contain finite RGB arrays of shape (224, 224, 3)"
                )
            if mask.shape != () or mask.dtype != np.bool_:
                raise ValueError("Transformed image masks must be scalar booleans")
        tokens = np.asarray(inputs["tokenized_prompt"])
        mask = np.asarray(inputs["tokenized_prompt_mask"])
        shape = (self.policy._model.max_token_len,)
        if (
            tokens.shape != shape
            or not np.issubdtype(tokens.dtype, np.integer)
            or mask.shape != shape
            or mask.dtype != np.bool_
        ):
            raise ValueError(
                "Transformed prompt must have fixed-length integer tokens and a boolean mask"
            )
        if key is None:
            key = self.jax.random.key(0)
        next_key, sample_key = self.jax.random.split(key)
        return Prepared(inputs=inputs, rng=sample_key, key=next_key)

    def infer(self, prepared: Sequence[Prepared]) -> list[dict[str, Any]]:
        """Stack once, sample once and apply the original output transform per row."""
        if not prepared:
            return []
        if any(type(item) is not Prepared for item in prepared):
            raise ValueError("Batch inference requires Prepared requests")
        inputs = self.jax.tree.map(
            lambda *values: self.jnp.stack(values),
            *(item.inputs for item in prepared),
        )
        # The scalar policy samples shape (1, horizon, model_dim), not wire dim7.
        # Independent keys and exactly that shape keep noise invariant when a
        # request changes batch position or its neighbouring sessions change.
        noise = self.jnp.concatenate(
            [
                self.jax.random.normal(
                    item.rng,
                    (1, self.policy._model.action_horizon, self.policy._model.action_dim),
                )
                for item in prepared
            ],
            axis=0,
        )
        started = time.monotonic()
        actions = self.policy._sample_actions(
            prepared[0].rng,
            self.observation.from_dict(inputs),
            noise=noise,
            **self.options,
        )
        actions = np.asarray(actions)  # Wait for the one JAX call before timing/output.
        if actions.shape != (len(prepared), 10, 32) or not np.isfinite(actions).all():
            raise ValueError("Model returned invalid batched actions")
        elapsed = (time.monotonic() - started) * 1000
        results = []
        for index in range(len(prepared)):
            result = self.policy._output_transform(
                {"state": np.asarray(inputs["state"][index]), "actions": actions[index]}
            )
            if not isinstance(result, dict):
                raise ValueError("Policy output transform must return a mapping")
            output = np.asarray(result.get("actions"))
            if (
                output.shape != (10, 7)
                or not np.issubdtype(output.dtype, np.floating)
                or not np.isfinite(output).all()
            ):
                raise ValueError(
                    "Policy output must contain finite floating actions of shape (10, 7)"
                )
            result["policy_timing"] = {"infer_ms": elapsed}
            results.append(result)
        return results
