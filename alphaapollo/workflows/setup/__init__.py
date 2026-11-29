"""Workflow validation, construction and component binding.

Importing the package does not acquire execution resources. The public composition
functions resolve lazily; concrete families remain independently importable.
"""

from importlib import import_module

__all__ = [
    "ExecutionResources",
    "WorkflowEnvironmentBinding",
    "WorkflowGenerationBinding",
    "WorkflowWorkspaceBinding",
    "compose_external_runtime",
    "compose_resources",
    "validate_composition_config",
    "validate_external_runtime_config",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module("alphaapollo.workflows.setup.composition"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
