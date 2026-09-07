"""Optional mathematical-engine tool adapters."""

from alphaapollo.common.execution.tools.math.regina import (
    REGINA_INSPECT_SPEC,
    REGINA_PROPOSE_OR_APPLY_SPEC,
    REGINA_TOOL_SPECS,
    KnotState,
    ReginaProcessClient,
    ReginaProcessError,
    ReginaToolExecutor,
    state_digest,
)

__all__ = [
    "REGINA_INSPECT_SPEC",
    "REGINA_PROPOSE_OR_APPLY_SPEC",
    "REGINA_TOOL_SPECS",
    "KnotState",
    "ReginaProcessClient",
    "ReginaProcessError",
    "ReginaToolExecutor",
    "state_digest",
]
