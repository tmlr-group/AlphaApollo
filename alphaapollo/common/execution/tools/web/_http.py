"""Canonical Core worker with the historical executable module path."""

import importlib
import sys

_owner = importlib.import_module("alphacore.execution.tools.web._http")
if __name__ == "__main__":
    _owner.main()
else:
    sys.modules[__name__] = _owner
