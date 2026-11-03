"""Compatibility path; canonical dataset preparation is owned by AlphaDiana.

Install ``alphaapollo[data]`` to use this legacy import or command. New callers
should import ``alphadiana.data_preprocess.core`` directly.
"""

import sys
from importlib import import_module

try:
    _owner = import_module("alphadiana.data_preprocess.core")
except ModuleNotFoundError as exc:
    if exc.name == "alphadiana" or (exc.name or "").startswith("alphadiana."):
        raise ModuleNotFoundError(
            "Dataset preparation moved to AlphaDiana; install alphaapollo[data]."
        ) from exc
    raise

sys.modules[__name__] = _owner
