"""Compatibility alias for :mod:`alphaapollo.task_service.worker`."""

import sys as _sys
from importlib import import_module as _import_module

_owner = _import_module("alphaapollo.task_service.worker")

if __name__ == "__main__":
    raise SystemExit(_owner.run_owned())
else:
    _sys.modules[__name__] = _owner
