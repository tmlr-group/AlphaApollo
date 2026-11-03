"""Compatibility entry for the canonical Diana conformance provider."""

import importlib
import sys

try:
    _owner = importlib.import_module("alphadiana.data_preprocess.bio.perturbhd.conformance")
except ImportError as exc:
    raise ImportError(
        "This entry requires AlphaDiana; install alphaapollo[evaluation,data]."
    ) from exc

sys.modules[__name__] = _owner
