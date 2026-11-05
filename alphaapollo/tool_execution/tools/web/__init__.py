"""Opt-in public Web tools. Importing their schemas performs no network I/O."""

from alphaapollo.tool_execution.tools.web.executor import (
    WEB_TOOL_IDS,
    WEB_TOOL_SPECS,
    WebToolExecutor,
    web_environment,
)
from alphaapollo.tool_execution.tools.web.web_fetch import WEB_FETCH_SPEC
from alphaapollo.tool_execution.tools.web.web_search import WEB_SEARCH_SPEC

__all__ = [
    "WEB_TOOL_IDS",
    "WEB_TOOL_SPECS",
    "WEB_FETCH_SPEC",
    "WEB_SEARCH_SPEC",
    "WebToolExecutor",
    "web_environment",
]
