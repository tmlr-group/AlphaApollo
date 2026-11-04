"""Adapter-driven working memory for configured Workflow executions.

Domain adapters decide which outputs become compact, source-attributed entries.
Raw provider turns, private scoring labels, tool logs, and telemetry never enter
this memory path implicitly."""

from importlib import import_module

__all__ = [
    "WORKFLOW_MEMORY_HEADER",
    "WORKFLOW_SCRATCHPAD_HEADER",
    "WorkflowMemoryAdapter",
    "WorkflowMemoryContext",
    "WorkflowMemorySession",
]

_EXPORTS = {
    "WORKFLOW_MEMORY_HEADER": "alphaapollo.workflows.memory.session",
    "WORKFLOW_SCRATCHPAD_HEADER": "alphaapollo.workflows.memory.session",
    "WorkflowMemoryAdapter": "alphaapollo.workflows.memory.session",
    "WorkflowMemoryContext": "alphaapollo.workflows.memory.session",
    "WorkflowMemorySession": "alphaapollo.workflows.memory.session",
}


def __getattr__(name: str):
    try:
        module = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
