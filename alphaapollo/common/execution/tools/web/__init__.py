"""Opt-in public Web tools. Importing their schemas performs no network I/O."""

from .executor import WEB_TOOL_IDS, WEB_TOOL_SPECS, WebToolExecutor, web_environment
from .web_fetch import WEB_FETCH_SPEC
from .web_search import WEB_SEARCH_SPEC

__all__ = [
    "WEB_TOOL_IDS",
    "WEB_TOOL_SPECS",
    "WEB_FETCH_SPEC",
    "WEB_SEARCH_SPEC",
    "WebToolExecutor",
    "web_environment",
]
