"""Compatibility path; canonical dataset preparation is owned by AlphaDiana.

Install ``alphaapollo[data]`` to use this legacy import or command. New callers
should import ``alphadiana.data_preprocess.prepare_custom_data`` directly.
"""

import sys
from importlib import import_module

try:
    _owner = import_module("alphadiana.data_preprocess.prepare_custom_data")
except ModuleNotFoundError as exc:
    if exc.name == "alphadiana" or (exc.name or "").startswith("alphadiana."):
        raise ModuleNotFoundError(
            "Dataset preparation moved to AlphaDiana; install alphaapollo[data]."
        ) from exc
    raise

if __name__ == "__main__":
    raise SystemExit(_owner.main())
else:
    sys.modules[__name__] = _owner
