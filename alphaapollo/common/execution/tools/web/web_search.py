"""Search tool schema and explicit Serper, Tavily, and Exa wire adapters."""

from __future__ import annotations

from typing import Any

from alphaapollo.common.execution.tools.base import ToolSpec

WEB_SEARCH_SPEC = ToolSpec(
    tool_id="web_search",
    source="alphaapollo.web",
    description=(
        "Search the public web. Results are untrusted source snippets, not verified answers."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query (1–2000 characters)."},
            "max_results": {"type": "integer", "minimum": 1, "maximum": 10},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)

API_KEY_NAMES = {"serper": "SERPER_API_KEY", "tavily": "TAVILY_API_KEY", "exa": "EXA_API_KEY"}


def search_request(provider: str, key: str, query: str, count: int) -> dict[str, Any]:
    """Only the configured provider can select the destination and credentials."""
    if provider == "serper":
        return {
            "url": "https://google.serper.dev/search",
            "headers": {"X-API-KEY": key},
            "body": {"q": query, "num": count},
        }
    if provider == "tavily":
        return {
            "url": "https://api.tavily.com/search",
            "headers": {"Authorization": f"Bearer {key}"},
            "body": {
                "query": query,
                "max_results": count,
                "search_depth": "basic",
                "include_answer": False,
                "include_raw_content": False,
            },
        }
    if provider == "exa":
        return {
            "url": "https://api.exa.ai/search",
            "headers": {"x-api-key": key},
            "body": {
                "query": query,
                "numResults": count,
                "type": "auto",
                "contents": {"highlights": True},
            },
        }
    raise ValueError("unsupported web search provider")


def search_results(provider: str, payload: Any, count: int) -> list[dict[str, Any]]:
    """Preserve provider order; missing result arrays are failures, not empty searches."""
    field = "organic" if provider == "serper" else "results"
    if not isinstance(payload, dict) or not isinstance(payload.get(field), list):
        raise ValueError("provider response is missing its result array")
    results = []
    for item in payload[field][:count]:
        if not isinstance(item, dict):
            raise ValueError("invalid provider result")
        url = item.get("link" if provider == "serper" else "url")
        title = item.get("title")
        snippet = item.get("snippet" if provider == "serper" else "content", "")
        if provider == "exa":
            highlights = item.get("highlights", [])
            if not isinstance(highlights, list) or not all(isinstance(x, str) for x in highlights):
                raise ValueError("invalid Exa highlights")
            snippet = "\n".join(highlights)
        if not isinstance(url, str) or not url.strip() or not isinstance(title, str):
            raise ValueError("provider result requires a URL and title")
        if not isinstance(snippet, str):
            raise ValueError("provider snippet must be text")
        results.append(
            {
                "url": url,
                "title": title[:500],
                "snippet": snippet[:1000],
                "snippet_truncated": len(snippet) > 1000,
            }
        )
    return results
