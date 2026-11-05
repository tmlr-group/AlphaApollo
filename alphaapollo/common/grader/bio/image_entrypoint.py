"""Compatibility import.

Canonical owner: ``alphaapollo.integrations.diana.grading.bio.image_entrypoint``.
"""

import sys
from importlib import import_module

_owner = import_module("alphaapollo.integrations.diana.grading.bio.image_entrypoint")

if __name__ == "__main__":
    raise SystemExit(_owner.main())
else:
    sys.modules[__name__] = _owner
