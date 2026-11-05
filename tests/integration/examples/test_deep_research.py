"""Exercise the real orchestrator/ReAct path with constructed model/MCP replies."""

import asyncio
import json
from dataclasses import replace

import pytest
from mcp import types

from alphaapollo.reasoning.agents.model import GenerationResponse, ToolCall
from examples.basic.deep_research.run import Config, research
from examples.basic.react_mcp.run import Config as ReactConfig


class Backend:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return replace(value, request_id=request.request_id)


class Session:
    def __init__(self, fail_first=False):
        self.fail_first = fail_first
        self.count = 0

    async def list_tools(self, cursor=None):
        return types.ListToolsResult(
            tools=[
                types.Tool(name=name, inputSchema={"type": "object"})
                for name in ("search", "visit")
            ]
        )

    async def call_tool(self, name, arguments, **kwargs):
        self.count += 1
        if self.fail_first and self.count == 1:
            raise TimeoutError("private endpoint credential")
        value = {
            "url": "https://example.org/source",
            "evidence": ["Verified fact."],
            "summary": "A finding",
            "evidence_artifact_id": "fixture-artifact",
            "start_char": 0,
            "end_char": 14,
            "truncated": False,
        }
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(value))],
            structuredContent=value,
            isError=False,
        )


def text(value):
    return GenerationResponse("fixture", value if isinstance(value, str) else json.dumps(value))


def plan(*questions):
    return text({"brief": "Research the topic.", "questions": list(questions)})


def visit():
    return GenerationResponse(
        "fixture",
        "",
        tool_calls=(
            ToolCall("v", "visit", '{"url":"https://example.org/source","goal":"Verify"}'),
        ),
    )


def report(source="S1"):
    return text(
        {
            "title": "Report",
            "sections": [{"title": "Finding", "body": "Verified fact.", "sources": [source]}],
            "limitations": ["Small source set."],
        }
    )


def run(tmp_path, backend, session=None, **overrides):
    return asyncio.run(
        research(
            "Investigate a topic",
            backend=backend,
            session=session or Session(),
            model="fixture",
            config=Config(researcher_config="unused.yaml", **overrides),
            researcher=ReactConfig(
                server={"command": "unused"},
                allowed_tools=["search", "visit"],
                max_turns=3,
                max_tool_calls=2,
            ),
            output_dir=tmp_path,
        )
    )


def test_plan_research_synthesis_and_evidence_binding(tmp_path):
    backend = Backend(
        plan("Question A", "Question B"), visit(), text("Note A"), visit(), text("Note B"), report()
    )
    result = run(tmp_path, backend)
    assert result["status"] == "completed"
    assert result["source_count"] == 2
    assert len(json.loads((tmp_path / "notes.json").read_text())) == 2
    markdown = (tmp_path / "report.md").read_text()
    assert "[S1]: <https://example.org/source>" in markdown
    assert "fixture-artifact" in markdown
    assert "Verified fact." in backend.requests[-1].messages[1]["content"]
    # Each researcher starts independently and does not inherit another's answer.
    assert "Note A" not in backend.requests[3].messages[1]["content"]


def test_no_evidence_never_generates_report(tmp_path):
    backend = Backend(plan("Question"), text("An unsupported answer"))
    result = run(tmp_path, backend)
    assert result["status"] == "insufficient_evidence"
    assert result["tasks"][0]["status"] == "no_evidence"
    assert not (tmp_path / "report.md").exists()
    assert len(backend.requests) == 2


def test_failed_research_is_partial_and_visible(tmp_path):
    backend = Backend(plan("Question A", "Question B"), visit(), visit(), text("Note B"), report())
    result = run(tmp_path, backend, Session(fail_first=True))
    assert result["status"] == "partial"
    assert result["tasks"][0]["error_type"] == "TimeoutError"
    assert "Incomplete research: Question A" in (tmp_path / "report.md").read_text()
    assert "private endpoint credential" not in (tmp_path / "notes.json").read_text()


def test_hallucinated_citation_does_not_publish_report(tmp_path):
    backend = Backend(plan("Question"), visit(), text("Note"), report("S999"))
    with pytest.raises(ValueError, match="unknown_source"):
        run(tmp_path, backend)
    assert not (tmp_path / "report.md").exists()
    assert (tmp_path / "sources.json").exists()


def test_plan_budget_fails_before_research(tmp_path):
    backend = Backend(plan("A", "B"))
    with pytest.raises(ValueError, match="budget"):
        run(tmp_path, backend, max_questions=1)
    assert len(backend.requests) == 1


def test_bad_planner_json_fails_loudly(tmp_path):
    with pytest.raises(ValueError):
        run(tmp_path, Backend(text("not JSON"), text("still not JSON")))
    assert not (tmp_path / "report.md").exists()


def test_cli_persists_partial_status_closes_resources_and_refuses_overwrite(tmp_path, monkeypatch):
    from argparse import Namespace
    from contextlib import asynccontextmanager

    from examples.basic.deep_research import run as module

    closed = []

    class Client(Session):
        async def initialize(self):
            pass

    @asynccontextmanager
    async def transport(*args, **kwargs):
        try:
            yield None, None
        finally:
            closed.append("transport")

    @asynccontextmanager
    async def session(*args, **kwargs):
        try:
            yield Client(fail_first=True)
        finally:
            closed.append("session")

    backend = Backend(plan("A", "B"), visit(), visit(), text("Note"), report())
    monkeypatch.setattr(module, "OpenAICompatibleGenerationBackend", lambda **kwargs: backend)
    monkeypatch.setattr(module, "stdio_client", transport)
    monkeypatch.setattr(module, "ClientSession", session)
    monkeypatch.setenv("ALPHAAPOLLO_MODEL", "fixture")
    monkeypatch.setenv("ALPHAAPOLLO_BASE_URL", "http://unused.example/v1")
    args = Namespace(question="Research topic", output_dir=tmp_path / "run")
    cfg = Config(researcher_config="unused.yaml")
    researcher = ReactConfig(server={"command": "unused"}, allowed_tools=["search", "visit"])
    assert asyncio.run(module.run_cli(args, cfg, researcher)) == 1
    assert closed == ["session", "transport"]
    assert json.loads((args.output_dir / "result.json").read_text())["status"] == "partial"
    assert (args.output_dir / "report.md").exists()
    with pytest.raises(FileExistsError):
        asyncio.run(module.run_cli(args, cfg, researcher))


def test_raw_page_fallback_reaches_writer_without_invented_quotes(tmp_path):
    class RawSession(Session):
        async def call_tool(self, name, arguments, **kwargs):
            value = {
                "url": "https://example.org/source",
                "evidence": [],
                "summary": "",
                "page_text": "Downloaded original source text.",
                "extraction_status": "raw_page",
                "warning": {"stage": "summary", "code": "invalid_summary_json"},
                "evidence_artifact_id": "raw-artifact",
                "start_char": 0,
                "end_char": 32,
                "truncated": False,
            }
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=json.dumps(value))],
                structuredContent=value,
                isError=False,
            )

    backend = Backend(plan("Question"), visit(), text("Note"), report())
    result = run(tmp_path, backend, RawSession())
    assert result["status"] == "completed"
    sources = json.loads((tmp_path / "sources.json").read_text())
    assert sources[0]["evidence"] == []
    assert sources[0]["page_text"] == "Downloaded original source text."
    assert sources[0]["extraction_status"] == "raw_page"
    assert "invalid_summary_json" in backend.requests[-1].messages[1]["content"]


def test_writer_recovers_from_truncation_and_keeps_attempts(tmp_path):
    backend = Backend(
        plan("Question"), visit(), text("Note"), replace(text(""), finish_reason="length"), report()
    )
    result = run(tmp_path, backend)
    assert result["status"] == "completed"
    attempts = json.loads((tmp_path / "writer-attempts.json").read_text())
    assert len(attempts) == 2
    assert attempts[0]["finish_reason"] == "length"
    assert backend.requests[-1].sampling.max_tokens == 8192
