"""The optional KG backend uses the same executor, artifacts and MCP serving path."""

import builtins
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

from alphaapollo.domains.bio.environment import build_bio_tool_bridge
from alphaapollo.domains.bio.tools import CORE_BIO_TOOL_IDS, BioScientificToolExecutor
from alphaapollo.domains.bio.tools.knowledge_graph import (
    KnowledgeGraphQuery,
    KnowledgeGraphQueryInput,
    make_kg_executor,
)
from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest


def composition(tmp_path):
    pytest.importorskip("alphadiana.bio.knowledge_graph")
    from alphadiana.bio.knowledge_graph import KnowledgeGraphSnapshot
    from alphadiana.data_preprocess.bio.prepare_knowledge_graph import prepare_snapshot

    path = tmp_path / "process.txt"
    path.write_text("A\tPPI\tB\nB\tbinds\tC\n")
    reference = tmp_path / "approved-process.txt"
    reference.write_text("A\tPPI\tB\nB\tbinds\tC\n")
    ref = prepare_snapshot(
        [
            {
                "source_id": "pertkge",
                "revision": "constructed-v1",
                "citation_url": "https://example.org/kg",
                "license": "constructed fixture",
                "coverage": "subset",
                "selection": "all constructed rows",
                "format": "pertkge_tsv",
                "inputs": {
                    "process": {
                        "path": str(path),
                        "reference_path": str(reference),
                    }
                },
            }
        ],
        base=tmp_path,
        out=tmp_path / "snapshot",
    )
    with KnowledgeGraphSnapshot(ref, base=tmp_path) as graph:
        node = graph.lookup("A")["nodes"][0]["node_id"]
    return {
        "snapshot": ref.model_dump(mode="json"),
        "candidate_nodes": {"TASK_A": [node], "TASK_B": []},
        "artifact_root": str(tmp_path / "artifacts"),
    }


def call(executor, arguments):
    response = executor.execute(
        ToolRequest(call_id="kg-call", tool_id="bio_kg_query", arguments=arguments, source="test"),
        ExecutionContext(session_id="kg-test"),
    )
    return response, json.loads(response.stdout) if response.stdout else None


def test_missing_canonical_kg_module_uses_legacy_provider(monkeypatch, tmp_path):
    legacy = ModuleType("alphadiana.bio.knowledge_graph")
    legacy.KGFileReference = object()
    legacy.KnowledgeGraphSnapshot = object()
    monkeypatch.setitem(sys.modules, legacy.__name__, legacy)
    monkeypatch.setitem(sys.modules, "alphadiana.benchmarks.bio.knowledge_graph", None)

    with pytest.raises(ValueError, match="requires task candidate bindings"):
        KnowledgeGraphQuery(None, base=tmp_path, candidate_nodes={})


def test_kg_provider_import_does_not_hide_missing_dependency(monkeypatch, tmp_path):
    original_import = builtins.__import__
    missing = ModuleNotFoundError("missing provider dependency", name="kg_provider_dependency")

    def import_module(name, *args, **kwargs):
        if name == "alphadiana.benchmarks.bio.knowledge_graph":
            raise missing
        if name == "alphadiana.bio.knowledge_graph":
            pytest.fail("missing provider dependency must reach the caller")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_module)
    with pytest.raises(ModuleNotFoundError) as error:
        KnowledgeGraphQuery(None, base=tmp_path, candidate_nodes={})
    assert error.value is missing


@pytest.mark.parametrize("legacy_export", [False, True])
def test_function_call_publishes_provenance_mapping_and_artifact(tmp_path, legacy_export):
    config = composition(tmp_path)
    if legacy_export:
        config["snapshot"]["sha256"] = "sha256:" + "a" * 64
    executor = make_kg_executor(config)
    try:
        response, payload = call(executor, {"candidate_ids": ["TASK_A", "TASK_B"], "max_hops": 2})
        assert response.exit_code == 0, response.stderr
        result = payload["result"]
        assert len(result["edges"]) == 2
        assert [c["status"] for c in result["candidates"]] == ["evidence", "unmapped"]
        assert result["schema_version"] == 2
        assert result["sources"][0]["revision"] == "constructed-v1"
        assert result["candidates"][0]["node_ids"] == config["candidate_nodes"]["TASK_A"]
        assert not {"snapshot_digest", "database_digest", "binding_digest"} & result.keys()
        assert str(tmp_path) not in json.dumps(payload)
        store = ArtifactStore(config["artifact_root"])
        assert json.loads(store.get(response.artifacts[0]))["data"] == result
        _, unmapped = call(executor, {"candidate_ids": ["TASK_B"]})
        assert unmapped["result"]["edges"] == []
        assert unmapped["result"]["candidates"][0]["status"] == "unmapped"
        _, absent_relation = call(executor, {"candidate_ids": ["TASK_A"], "relations": ["missing"]})
        assert absent_relation["result"]["candidates"][0]["status"] == "no_match"
    finally:
        executor.close()


def test_manifest_without_hash_still_requires_matching_reference(tmp_path):
    config = composition(tmp_path)
    manifest = Path(config["snapshot"]["path"])
    values = json.loads(manifest.read_bytes())
    values["node_count"] += 1
    manifest.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="changed JSON evidence"):
        make_kg_executor(config)


@pytest.mark.parametrize(
    "arguments",
    [
        {"candidate_ids": ["OUTSIDE"]},
        {"candidate_ids": ["TASK_A", "TASK_A"]},
        {"candidate_ids": ["TASK_A"], "max_hops": 3},
        {"candidate_ids": ["TASK_A"], "max_edges": 101},
        {"candidate_ids": ["TASK_A"], "include_experimental_effects": True},
        {"candidate_ids": ["TASK_A"], "sql": "select * from edges"},
        {"candidate_ids": ["TASK_A"], "path": "/tmp/data"},
        {"candidate_ids": ["TASK_A"], "max_database_bytes": 32 * 1024**3},
    ],
)
def test_model_cannot_expand_grants_or_query_authority(tmp_path, arguments):
    executor = make_kg_executor(composition(tmp_path))
    try:
        response, _ = call(executor, arguments)
        assert response.exit_code == 2
    finally:
        executor.close()


def test_stale_binding_fails_at_composition_and_plain_apollo_import_stays_optional(tmp_path):
    config = composition(tmp_path)
    config["candidate_nodes"]["TASK_A"] = ["absent-node"]
    with pytest.raises(ValueError, match="absent"):
        make_kg_executor(config)
    assert "bio_kg_query" not in CORE_BIO_TOOL_IDS
    # This module itself imports without Diana; only constructing a backend does.
    import subprocess

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from alphaapollo.domains.bio.tools import KnowledgeGraphQueryInput; "
            "assert 'alphadiana.bio.knowledge_graph' not in sys.modules",
        ],
        check=True,
    )


def test_bridge_closes_owned_snapshot(tmp_path):
    executor = make_kg_executor(composition(tmp_path))
    bridge = build_bio_tool_bridge(executor)
    bridge.close()
    bridge.close()
    with pytest.raises(RuntimeError, match="closed"):
        executor._knowledge_graph.query(KnowledgeGraphQueryInput(candidate_ids=["TASK_A"]))


@pytest.mark.parametrize("budget", [0, True, 1.5, 1])
def test_operator_database_budget_is_enforced_before_query(tmp_path, budget):
    config = composition(tmp_path)
    config["max_database_bytes"] = budget
    with pytest.raises(ValueError, match="budget"):
        make_kg_executor(config)


def test_executor_rejects_kg_binding_to_a_different_task(tmp_path):
    config = composition(tmp_path)
    backend = KnowledgeGraphQuery(
        config["snapshot"], base=tmp_path, candidate_nodes=config["candidate_nodes"]
    )
    try:
        with pytest.raises(ValueError, match="exactly"):
            BioScientificToolExecutor(
                artifact_store=ArtifactStore(tmp_path / "unused"),
                state_predictor=lambda **kw: None,
                benchmark_validator=lambda **kw: None,
                state_revision="disabled",
                benchmark_revision="disabled",
                frozen_candidate_ids=["OUTSIDE"],
                allowed_tool_ids=["bio_kg_query"],
                knowledge_graph=backend,
            )
    finally:
        backend.close()


def test_real_stdio_mcp_returns_same_graph_as_function_call(tmp_path):
    mcp = pytest.importorskip("mcp")
    import anyio
    from mcp.client.stdio import stdio_client

    config = composition(tmp_path)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    arguments = {"candidate_ids": ["TASK_A", "TASK_B"], "max_hops": 2}
    executor = make_kg_executor(config)
    try:
        _, expected = call(executor, arguments)
    finally:
        executor.close()

    async def run():
        params = mcp.StdioServerParameters(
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
            env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")},
        )
        async with stdio_client(params) as streams:
            async with mcp.ClientSession(*streams) as client:
                await client.initialize()
                assert [t.name for t in (await client.list_tools()).tools] == ["bio_kg_query"]
                response = await client.call_tool("bio_kg_query", arguments)
                assert not response.isError
                envelope = response.structuredContent
                payload = json.loads(envelope["stdout"]) if "stdout" in envelope else envelope
                assert payload["result"] == expected["result"]

    anyio.run(run)
