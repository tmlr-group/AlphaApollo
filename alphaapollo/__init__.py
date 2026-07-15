"""AlphaApollo top-level package.

Top-level workflow re-exports (``evo`` / ``rl`` / ``sft`` / ``test``) are resolved
LAZILY (PEP 562) so that ``import alphaapollo.<subpackage>`` does NOT eagerly
pull in verl-coupled modules (``workflows.api`` → verl). This keeps verl-free
leaf packages — notably :mod:`alphaapollo.learning.off_policy.pretrain` — importable in a runtime
that does not have verl installed (e.g. the standalone Megatron-LM pretrain
runtime). The names are still available as ``alphaapollo.evo`` etc.; they are
just imported on first attribute access.
"""

__all__ = ["rl", "sft", "test", "evo"]

_LAZY_WORKFLOW_APIS = ("evo", "rl", "sft", "test")


def __getattr__(name):
    if name in _LAZY_WORKFLOW_APIS:
        from .workflows import api as _api

        value = getattr(_api, name)
        globals()[name] = value  # cache so subsequent access is direct
        return value
    raise AttributeError(f"module 'alphaapollo' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_WORKFLOW_APIS))
