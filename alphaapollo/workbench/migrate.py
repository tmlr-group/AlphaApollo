"""Compatibility alias for :mod:`alphaapollo.task_service.migrate`."""

import sys as _sys
from importlib import import_module as _import_module

_owner = _import_module("alphaapollo.task_service.migrate")

if __name__ == "__main__":
    raise SystemExit(_owner.main())
else:
    _sys.modules[__name__] = _owner
