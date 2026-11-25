"""Real GraphRAG local context construction with a deterministic embeddings endpoint."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("graphrag")

from alphaapollo.domains.bio.tools.graphrag import prepare_index
from alphaapollo.domains.bio.tools.knowledge_graph import make_kg_executor
from alphaapollo.tool_execution import ExecutionContext, ToolRequest


@pytest.fixture
def graph_config(tmp_path, monkeypatch):
    from alphadiana.bio.knowledge_graph import KnowledgeGraphSnapshot
    from alphadiana.data_preprocess.bio.prepare_knowledge_graph import prepare_snapshot

    raw = "A\tconnects\tB\nB\tpathway\tPathwayP\nA\tbranch\tDistractor\nOutside\tpathway\tSecretP\n"
    path = tmp_path / "process.tsv"
    path.write_text(raw)
    approved = tmp_path / "approved.tsv"
    approved.write_text(raw)
    ref = prepare_snapshot(
        [
            dict(
                source_id="pertkge",
                revision="toy",
                coverage="subset",
                license="constructed",
                citation_url="https://example.org/fixture",
                selection="4 rows",
                format="pertkge_tsv",
                inputs={"process": {"path": str(path), "reference_path": str(approved)}},
            )
        ],
        base=tmp_path,
        out=tmp_path / "kg",
    )
    with KnowledgeGraphSnapshot(ref, base=tmp_path) as graph:
        seed = graph.lookup("A")["nodes"][0]["node_id"]

    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(req["input"])

            def vector(text):
                if "PathwayP" in text:
                    return [1, 0, 0]
                if "Distractor" in text:
                    return [0, 1, 0]
                return [0, 0, 1]

            data = [
                {"object": "embedding", "index": i, "embedding": vector(t)}
                for i, t in enumerate(req["input"])
            ]
            body = json.dumps(
                {
                    "object": "list",
                    "model": "fixture-v1",
                    "data": data,
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    monkeypatch.setenv("KG_TEST_KEY", "constructed")
    cfg = {
        "snapshot": ref.model_dump(),
        "candidate_nodes": {"TEST_A": [seed], "TEST_UNKNOWN": []},
        "artifact_root": str(tmp_path / "artifacts"),
        "graphrag": {
            "profile": "graphrag_local_v1",
            "index_path": str(tmp_path / "index.json"),
            "embedding_model": "fixture-v1",
            "dimension": 3,
            "api_key_env": "KG_TEST_KEY",
            "base_url": f"http://127.0.0.1:{server.server_port}/v1",
        },
    }
    try:
        prepare_index(cfg)
        yield cfg, calls
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def invoke(ex, **arguments):
    return ex.execute(
        ToolRequest(
            call_id="query-1", tool_id="bio_kg_query", arguments=arguments, source="fixture"
        ),
        ExecutionContext(session_id="s"),
    )


def test_question_selects_original_edges_and_preserves_grants(graph_config):
    cfg, calls = graph_config
    ex = make_kg_executor(cfg)
    try:
        spec = ex.catalog.list_specs()[0]
        assert "question" in spec.parameters["properties"]
        first = {"candidate_ids": ["TEST_A"], "question": "PathwayP", "max_edges": 2, "max_hops": 2}
        a = invoke(ex, **first)
        assert a.exit_code == 0, a.stderr
        result = json.loads(a.stdout)["result"]
        assert [e["relation"] for e in result["edges"]] == ["connects", "pathway"]
        assert all(e["source_id"] == "pertkge" and e["locator"] for e in result["edges"])
        assert result["retrieval"]["selected_edge_ids"] == [e["edge_id"] for e in result["edges"]]
        b = json.loads(invoke(ex, **{**first, "question": "Distractor", "max_edges": 1}).stdout)[
            "result"
        ]
        assert [e["relation"] for e in b["edges"]] == ["branch"]
        assert b["truncated"]
        plain = json.loads(invoke(ex, candidate_ids=["TEST_A"], max_hops=2, max_edges=1).stdout)[
            "result"
        ]
        assert "retrieval" not in plain
        count = len(calls)
        assert invoke(ex, candidate_ids=["Outside"], question="SecretP").exit_code != 0
        assert invoke(ex, candidate_ids=["TEST_A"], question="  ").exit_code != 0
        empty = json.loads(invoke(ex, candidate_ids=["TEST_UNKNOWN"], question="PathwayP").stdout)[
            "result"
        ]
        assert empty["candidates"][0]["status"] == "unmapped" and len(calls) == count
        assert "SecretP" not in json.dumps(calls)
        bounded = json.loads(invoke(ex, **{**first, "max_edges": 1}).stdout)["result"]
        assert all(e["relation"] != "pathway" for e in bounded["edges"])
        filtered = json.loads(invoke(ex, **{**first, "relations": ["branch"]}).stdout)["result"]
        assert [e["relation"] for e in filtered["edges"]] == ["branch"]

    finally:
        ex.close()


def test_stale_index_rejected_before_serving(graph_config):
    cfg, _ = graph_config
    path = Path(cfg["graphrag"]["index_path"])
    data = json.loads(path.read_bytes())
    next(iter(data["projection"]["edges"].values()))["locator"] = "changed"
    path.chmod(0o600)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="does not match"):
        make_kg_executor(cfg)


def test_real_mcp_returns_direct_graph_context(graph_config, tmp_path):
    import mcp
    from mcp.client.stdio import stdio_client

    cfg, _ = graph_config
    path = tmp_path / "provider.json"
    path.write_text(json.dumps(cfg))
    args = {"candidate_ids": ["TEST_A"], "question": "PathwayP", "max_hops": 2, "max_edges": 2}
    ex = make_kg_executor(cfg)
    try:
        expected = json.loads(invoke(ex, **args).stdout)["result"]
    finally:
        ex.close()

    async def query():
        server = mcp.StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "alphaapollo.domains.bio.tools.mcp",
                "--factory",
                "alphaapollo.domains.bio.tools.knowledge_graph:make_kg_executor",
                "--config",
                str(path),
                "--tools",
                "bio_kg_query",
                "--max-tool-calls",
                "1",
            ],
            env={"KG_TEST_KEY": "constructed", "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
        )
        async with stdio_client(server) as streams, mcp.ClientSession(*streams) as client:
            await client.initialize()
            (tool,) = (await client.list_tools()).tools
            assert "question" in tool.inputSchema["properties"]
            reply = await client.call_tool("bio_kg_query", args)
            assert not reply.isError, reply.content
            payload = reply.structuredContent
            if "stdout" in payload:
                payload = json.loads(payload["stdout"])
            assert payload["result"] == expected

    asyncio.run(query())


def test_embedding_failure_is_a_failed_tool_call(graph_config, monkeypatch):
    from alphaapollo.domains.bio.tools import graphrag

    cfg, _ = graph_config
    ex = make_kg_executor(cfg)

    def unavailable(*args):
        raise RuntimeError("service unavailable")

    monkeypatch.setattr(graphrag, "_embed", unavailable)
    try:
        response = invoke(ex, candidate_ids=["TEST_A"], question="PathwayP")
        assert response.exit_code != 0
        assert not response.artifacts
    finally:
        ex.close()


def test_equal_display_names_retain_distinct_canonical_ids(graph_config):
    cfg, _ = graph_config
    ex = make_kg_executor(cfg)
    try:
        # Both labels are the same. Only canonical endpoint IDs carry identity.
        pool = {
            "nodes": [{"node_id": key, "name": "shared"} for key in ("root", "first", "second")],
            "edges": [
                {
                    "edge_id": k,
                    "subject": "root",
                    "object": end,
                    "relation": "related",
                    "locator": k,
                }
                for k, end in [("row1", "first"), ("row2", "second")]
            ],
            "max_hops": 1,
            "truncated": False,
        }
        backend = ex._knowledge_graph._retrieval
        backend.vectors = {"row1": [1, 0, 0], "row2": [0, 1, 0]}
        backend.select(pool, ["root"], "PathwayP", 1)
        assert [e["locator"] for e in pool["edges"]] == ["row1"]
        assert {n["node_id"] for n in pool["nodes"]} == {"root", "first"}
    finally:
        ex.close()
