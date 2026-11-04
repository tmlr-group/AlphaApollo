"""Compatibility entry for the canonical Diana prepare_robocasa provider."""

import importlib
import sys

try:
    _owner = importlib.import_module("alphadiana.data_preprocess.robotics.prepare_robocasa")
except ImportError as exc:
    raise ImportError("This entry requires AlphaDiana; install alphaapollo[data].") from exc

sys.modules[__name__] = _owner

if __name__ == "__main__":
    raise SystemExit(_owner.main())
