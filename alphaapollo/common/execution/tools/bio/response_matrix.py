"""Compatibility exports; implementation lives in ``response_matrix_inspection``."""

from .response_matrix_inspection import (
    AxisInfo as AxisInfo,
)
from .response_matrix_inspection import (
    ResponseMatrixInspectResult as ResponseMatrixInspectResult,
)
from .response_matrix_inspection import (
    create_response_matrix_sandbox as create_response_matrix_sandbox,
)
from .response_matrix_inspection import (
    inspect_matrix as inspect_matrix,
)

__all__ = [
    "AxisInfo",
    "ResponseMatrixInspectResult",
    "inspect_matrix",
    "create_response_matrix_sandbox",
]
