"""Static single-model ``ModelRouter`` seam (03-03 Task 2, D-09 / D-19).

The MVP router is a deliberate passthrough: ``route(context) -> model_config``
returns the SAME pinned harness model config for EVERY call, regardless of
context. It exists purely as a stable seam so a Phase-8 *learned* router can drop
in behind the identical ``route()`` signature without touching any caller.

Pinned harness model (D-19, using the PHASES.md-sanctioned ``Qwen3-4B`` fallback):
``Qwen/Qwen3-4B-Instruct-2507`` served from the local snapshot path via vLLM. The
SAME pinned model serves propose, revise, AND the 03-08 weak-judge (D-17e): the
JudgeClient adapter (03-06 wiring) consumes this config through the ``SessionLLM``
seam, so the judge runs on the identical Qwen3-4B endpoint with the same
thinking-off default (D-19a).

Lifecycle: the loop emits the ``MODEL_ROUTE`` lifecycle point (via the
Orchestrator) around each ``route()`` call. ``MODEL_ROUTE`` maps to ``None`` in
``LIFECYCLE_EMITS_TRAJECTORY`` (schema/events.py) — it is an observe-only hook
that emits no ``TrajectoryEvent``.

Fail-loud shape mirrors ``ToolRegistry.get`` (execution/tool_registry.py): a
lookup never returns ``None``; an unconfigured router (no usable pinned model)
raises ``ModelRouterError`` immediately.

NO verl import (XCUT-02). stdlib + alphaapollo only.
"""

from __future__ import annotations

import copy
import logging

logger = logging.getLogger(__name__)

# The pinned standard-harness model (D-19). Recorded exactly so solve-rate deltas
# attribute to the harness, not a silent model swap. Uses the PHASES.md-sanctioned
# `Qwen3-4B` fallback (`Qwen/Qwen3-4B-Instruct-2507`); the larger `Qwen/Qwen3-8B`
# at `/data0/models/hub/Qwen3-8B` remains the documented alternative.
_PINNED_MODEL_CONFIG: dict = {
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "model_path": "/data0/models/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554",
    "temperature": 0.0,
    "max_tokens": 4096,
}


class ModelRouterError(Exception):
    """Raised when the router has no usable model to route to (fail loud)."""


class ModelRouter:
    """Static single-model router behind a stable ``route()`` seam (D-09).

    Every ``route(context)`` returns the one pinned model config, regardless of
    ``context``. The config is a plain ``dict`` shaped so the ``SessionLLM`` seam
    (propose/revise/judge) can consume it directly, and so a Phase-8 learned
    router can replace this class behind the identical ``route()`` signature.

    ``model_config`` defaults to the pinned harness config (deep-copied so the
    module-level constant can never be mutated by a caller). Passing an explicit
    config overrides it verbatim (e.g. to pin the larger ``Qwen3-8B`` alternative).
    """

    def __init__(self, *, model_config: dict | None = None) -> None:
        if model_config is None:
            self._model_config: dict | None = copy.deepcopy(_PINNED_MODEL_CONFIG)
        else:
            # Store the caller's config as-is (verbatim passthrough); an EMPTY
            # dict is an explicitly-unconfigured router and fails loud at route().
            self._model_config = dict(model_config)

    def route(self, context: dict | None = None) -> dict:
        """Return the pinned model config for ``context`` (ignored — static, D-09).

        Args:
            context: Routing context (branch/problem hints). Accepted for the
                seam shape and to let a Phase-8 learned router use it; the MVP
                router ignores it entirely.

        Returns:
            The pinned model config ``dict`` (a fresh copy per call so callers
            cannot mutate router state). NEVER ``None``.

        Raises:
            ModelRouterError: if the router has no usable model configured
                (``None`` or empty config) — fail loud, mirroring
                ``ToolRegistry.get``.
        """
        if not self._model_config:  # None or empty -> unconfigured
            raise ModelRouterError(
                "ModelRouter has no model configured; cannot route "
                "(expected the pinned Qwen/Qwen3-4B-Instruct-2507 config or an explicit override)"
            )
        # Defensive: a config without a model id is not routable.
        if not self._model_config.get("model"):
            raise ModelRouterError(
                f"ModelRouter config missing a 'model' id: {self._model_config!r}"
            )
        logger.debug("ModelRouter.route -> %s", self._model_config["model"])
        return copy.deepcopy(self._model_config)


__all__ = [
    "ModelRouter",
    "ModelRouterError",
]
