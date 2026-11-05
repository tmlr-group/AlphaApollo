"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.runtime.containers``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.runtime.containers")

if __name__ == "__main__":
    raise SystemExit(_owner.main())
else:
    sys.modules[__name__] = _owner
