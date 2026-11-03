"""Compatibility import.

Canonical implementation: alphadiana.data_preprocess.math.horizon_math.qualification."""

import sys
from importlib import import_module

try:
    _owner = import_module("alphadiana.data_preprocess.math.horizon_math.qualification")
except ModuleNotFoundError as exc:
    if exc.name == "alphadiana" or (exc.name or "").startswith("alphadiana."):
        raise ModuleNotFoundError(
            "Dataset preparation moved to AlphaDiana; install alphaapollo[data]."
        ) from exc
    raise

if __name__ == "__main__":
    main = getattr(_owner, "main", None)
    if main is not None:
        raise SystemExit(main())
else:
    sys.modules[__name__] = _owner
