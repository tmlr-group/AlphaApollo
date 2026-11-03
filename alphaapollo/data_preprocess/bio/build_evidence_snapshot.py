"""Compatibility entry for the canonical Diana build_evidence_snapshot provider."""

import importlib
import sys

try:
    _owner = importlib.import_module("alphadiana.data_preprocess.bio.build_evidence_snapshot")
except ImportError as exc:
    raise ImportError(
        "This entry requires AlphaDiana; install alphaapollo[evaluation,data]."
    ) from exc

if __name__ == "__main__":
    raise SystemExit(_owner.main())

sys.modules[__name__] = _owner
