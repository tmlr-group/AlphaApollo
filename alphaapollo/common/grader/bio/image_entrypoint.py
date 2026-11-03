"""Compatibility entry for the canonical Diana image_entrypoint provider."""

import importlib
import sys

try:
    _owner = importlib.import_module("alphadiana.scorer.bio.image_entrypoint")
except ImportError as exc:
    raise ImportError(
        "This entry requires AlphaDiana; install alphaapollo[evaluation,data]."
    ) from exc

if __name__ == "__main__":
    raise SystemExit(_owner.main())

sys.modules[__name__] = _owner
