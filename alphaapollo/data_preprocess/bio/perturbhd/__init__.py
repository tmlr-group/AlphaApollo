"""Compatibility entry for the canonical Diana __init__ provider."""

import importlib

try:
    _owner = importlib.import_module("alphadiana.data_preprocess.bio.perturbhd")
except ImportError as exc:
    raise ImportError(
        "This entry requires AlphaDiana; install alphaapollo[evaluation,data]."
    ) from exc


def __getattr__(name):
    return getattr(_owner, name)


__all__ = getattr(_owner, "__all__", [])
