"""Compatibility entry for the canonical Diana sandbox provider."""

import importlib
import sys

try:
    _owner = importlib.import_module("alphadiana.scorer.bio.sandbox")
except ImportError as exc:
    raise ImportError(
        "This entry requires AlphaDiana; install alphaapollo[evaluation,data]."
    ) from exc

sys.modules[__name__] = _owner
