"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.runtime.backends.robodojo.worker``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.runtime.backends.robodojo.worker")

if __name__ == "__main__":
    raise SystemExit(_owner.main())
else:
    sys.modules[__name__] = _owner
