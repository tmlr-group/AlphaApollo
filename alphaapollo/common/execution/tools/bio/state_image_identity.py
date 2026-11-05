"""Compatibility import.

Canonical owner: ``alphaapollo.domains.bio.tools.state_image_identity``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.domains.bio.tools.state_image_identity")

if __name__ == "__main__":
    raise SystemExit(_owner.main())
else:
    sys.modules[__name__] = _owner
