"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.tools.serving.sam3``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.tools.serving.sam3")

if __name__ == "__main__":
    raise SystemExit(_owner.main())
else:
    sys.modules[__name__] = _owner
