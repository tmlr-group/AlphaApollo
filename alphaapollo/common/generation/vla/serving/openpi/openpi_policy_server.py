"""Compatibility import.

Canonical owner: ``alphaapollo.domains.robotics.policy.serving.openpi.openpi_policy_server``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.robotics.policy.serving.openpi.openpi_policy_server")

if __name__ == "__main__":
    raise SystemExit(_owner.main())
else:
    sys.modules[__name__] = _owner
