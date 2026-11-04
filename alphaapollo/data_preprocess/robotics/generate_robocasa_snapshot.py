"""Compatibility entry for the canonical Diana generate_robocasa_snapshot provider."""

import importlib
import sys

try:
    _owner = importlib.import_module(
        "alphadiana.data_preprocess.robotics.generate_robocasa_snapshot"
    )
except ImportError as exc:
    raise ImportError("This entry requires AlphaDiana; install alphaapollo[data].") from exc

sys.modules[__name__] = _owner

if __name__ == "__main__":
    raise SystemExit(_owner.main())
