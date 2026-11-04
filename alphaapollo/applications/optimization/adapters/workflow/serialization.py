"""Exact compatibility alias for the canonical Apollo integration owner."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module(
    "alphaapollo.integrations.hebe.adapters.workflow.serialization"
)
