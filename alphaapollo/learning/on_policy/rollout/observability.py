"""Compatibility alias for the canonical Hebe training provider."""

import importlib
import sys

try:
    _owner = importlib.import_module(
        "alphahebe.integrations.apollo.on_policy.rollout.observability"
    )
except ModuleNotFoundError as exc:
    if exc.name != "alphahebe":
        raise
    raise ImportError("Install alphaapollo[learning] to use the Hebe training provider.") from exc

sys.modules[__name__] = _owner
