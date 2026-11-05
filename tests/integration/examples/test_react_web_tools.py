"""Synthetic web and summary responses, no provider API calls."""

import asyncio
import json
from types import SimpleNamespace

from alphaapollo.tool_execution.tools.base import ToolResponse
from examples.basic.react_mcp.web_server import WebTools, make_server


class Executor:
    def __init__(self):
        self.calls = []

    def execute(self, request, context):
        self.calls.append(request)
        if request.tool_id == "web_search":
            value = {
                "query": request.arguments["query"],
                "results": [{"url": "https://example.org", "snippet": "Evidence"}],
                "evidence_artifact_id": "search-evidence",
            }
        else:
            value = {
                "text": "The verified number is 42.",
                "url": "https://example.org",
                "start_char": request.arguments["start_char"],
                "end_char": 26,
                "total_chars": 100,
                "truncated": True,
                "evidence_artifact_id": "page-evidence",
            }
        return ToolResponse(request.call_id, request.tool_id, stdout=json.dumps(value))


class Summary:
    def __init__(self, quote="The verified number is 42."):
        self.quote = quote
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return SimpleNamespace(
            content=json.dumps({"evidence": [self.quote], "summary": "42"}),
            tool_calls=(),
            finish_reason="stop",
            usage={"total_tokens": 50},
        )


def test_search_batch_reuses_existing_provider_executor():
    executor = Executor()
    tool = WebTools(executor, Summary(), "summary-fixture")
    reply = tool.search(["first query", "second query"])
    assert not reply.isError
    assert len(reply.structuredContent["results"]) == 2
    assert [r.tool_id for r in executor.calls] == ["web_search", "web_search"]
    assert tool.search([]).isError
    assert tool.search(["q"] * 4).isError


def test_visit_conditions_summary_on_goal_and_preserves_partial_evidence():
    executor, summary = Executor(), Summary()
    reply = WebTools(executor, summary, "summary-fixture").visit(
        "https://example.org", "Find number"
    )
    assert not reply.isError
    value = reply.structuredContent
    assert value["evidence_artifact_id"] == "page-evidence"
    assert value["truncated"] is True
    assert value["summary_usage"]["total_tokens"] == 50
    assert "Find number" in summary.requests[0].messages[1]["content"]
    assert executor.calls[0].arguments["max_chars"] == 8000


def test_invented_quote_is_rejected_with_raw_evidence_retained():
    reply = WebTools(Executor(), Summary("invented"), "summary-fixture").visit(
        "https://example.org", "Find number"
    )
    assert not reply.isError
    assert reply.structuredContent["evidence_artifact_id"] == "page-evidence"
    assert reply.structuredContent["summary"] == ""
    assert reply.structuredContent["evidence"] == []
    assert reply.structuredContent["page_text"] == "The verified number is 42."
    assert reply.structuredContent["warning"]["code"] == "evidence_is_not_a_verbatim_quote"


def test_mcp_schema_exposes_search_and_goal_directed_visit():
    server = make_server(WebTools(Executor(), Summary(), "summary-fixture"))
    tools = asyncio.run(server.list_tools())
    catalog = {t.name: t.inputSchema for t in tools}
    assert set(catalog) == {"search", "visit"}
    assert catalog["search"]["properties"]["query"]["type"] == "array"
    assert set(catalog["visit"]["required"]) == {"url", "goal"}


def test_failed_fetch_preserves_safe_error_code():
    class FailedExecutor:
        def execute(self, request, context):
            return ToolResponse(
                request.call_id,
                request.tool_id,
                exit_code=1,
                stderr='{"error":"access_denied","http_status":403}',
            )

    value = WebTools(FailedExecutor(), Summary(), "fixture").visit("https://example.org", "Read")
    assert value.isError
    assert value.structuredContent["error"] == {
        "stage": "fetch",
        "code": "access_denied",
        "http_status": 403,
    }


def test_invalid_summary_retains_readable_page():
    class InvalidSummary:
        def generate(self, request):
            return SimpleNamespace(
                content="not JSON", tool_calls=(), finish_reason="stop", usage={}
            )

    value = WebTools(Executor(), InvalidSummary(), "fixture").visit("https://example.org", "Read")
    assert not value.isError
    assert value.structuredContent["warning"]["code"] == "invalid_summary_json"
    assert value.structuredContent["extraction_status"] == "raw_page"
    assert value.structuredContent["evidence"] == []
    assert value.structuredContent["page_text"] == "The verified number is 42."


def test_excluded_benchmark_sources_are_removed_before_model_observation():
    tool = WebTools(Executor(), Summary(), "fixture", blocked_url_patterns=["*example.org*"])
    search = tool.search(["question"])
    assert search.structuredContent["results"][0]["results"] == []
    assert search.structuredContent["results"][0]["excluded_results"] == 1
    assert "Evidence" not in search.content[0].text
    count = len(tool.executor.calls)
    visit = tool.visit("https://example.org/answers.json", "Find answer")
    assert visit.isError
    assert visit.structuredContent["error"]["code"] == "excluded_source"
    assert len(tool.executor.calls) == count


def test_redirect_to_excluded_source_is_not_returned():
    tool = WebTools(Executor(), Summary(), "fixture", blocked_url_patterns=["*example.org*"])
    reply = tool.visit("https://allowed.example/redirect", "Find answer")
    assert reply.isError
    assert "page_text" not in reply.structuredContent
    assert not tool.backend.requests
