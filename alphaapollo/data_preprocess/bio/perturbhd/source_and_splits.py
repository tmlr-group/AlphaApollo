"""Compatibility entry for the canonical Diana source_and_splits provider."""

import importlib
import sys

try:
    _owner = importlib.import_module("alphadiana.data_preprocess.bio.perturbhd.source_and_splits")
except ImportError as exc:
    raise ImportError(
        "This entry requires AlphaDiana; install alphaapollo[evaluation,data]."
    ) from exc

sys.modules[__name__] = _owner
