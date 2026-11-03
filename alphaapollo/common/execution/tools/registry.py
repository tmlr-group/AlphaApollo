"""Apollo default catalog composed with Core's strict schema validation."""

from collections.abc import Iterable

from alphacore.execution.tools import registry as _owner
from alphacore.execution.tools.registry import ToolCatalog as _CoreToolCatalog

from alphaapollo.common.execution.tools.base import ToolSpec, list_tool_specs


class ToolCatalog(_CoreToolCatalog):
    def __init__(self, specs: Iterable[ToolSpec] | None = None) -> None:
        super().__init__(list_tool_specs(include_internal=True) if specs is None else specs)


def __getattr__(name):
    return getattr(_owner, name)
