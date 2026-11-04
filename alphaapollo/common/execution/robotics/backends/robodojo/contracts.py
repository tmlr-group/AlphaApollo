"""Compatibility entry for the canonical Diana contracts provider."""

import importlib
import sys

try:
    _owner = importlib.import_module(
        "alphadiana.data_preprocess.robotics.protocols.robodojo_contracts"
    )
except ImportError as exc:
    raise ImportError("This entry requires AlphaDiana; install alphaapollo[data].") from exc

sys.modules[__name__] = _owner
