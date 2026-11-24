"""Exercise the optional Apollo handoff against an actual Diana vcworld-kg checkout."""

import asyncio
import csv
import json
import os
import sys
from functools import partial
from pathlib import Path
from queue import Queue
from threading import Thread

import pytest


def test_rrs_fullsqlite_verifier_and_existing_mcp(tmp_path, monkeypatch):
    root = os.environ.get("DIANA_VCWORLD_CHECKOUT")
    if not root:
        pytest.skip("set DIANA_VCWORLD_CHECKOUT to the Diana vcworld-kg checkout")
    pytest.importorskip("graphrag")
    import mcp
    from mcp.client.stdio import stdio_client

    from alphaapollo.domains.bio.tools.rrs_graphrag import (
        RRSPathRanker,
        build_rrs_index,
        iter_rrs_sqlite_edges,
    )

    root = Path(root).resolve()
    monkeypatch.syspath_prepend(str(root / "scripts/vcworld_kg"))
    import local_verifier
    from full_graph import FullSQLite
    from verification_report import render_verification_report
    from verify_text import ACTIVITY, HUMAN, EntityIndex, rule_extract, verify_text

    # Two directed alternatives. One has per-hop proofs but no whole-chain record.
    manifest = {"predicates": {ACTIVITY: "R1"}, "source_codes": ["constructed"]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "snapshot.sha256").write_text("constructed-snapshot")
    symbols = ["ALPHA", "RED", "BLUE", "OMEGA"]
    ids = ["UniProtKB:" + name for name in symbols]
    labels = tmp_path / "hgnc.tsv"
    labels.write_text(
        "symbol\tname\talias_symbol\tprev_symbol\tentrez_id\tuniprot_ids\n"
        + "".join(f"{s}\t{s}\t\t\t\t{s}\n" for s in symbols)
    )

    def write_csv(name, rows):
        with (tmp_path / name).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["fixture"])
            writer.writerows(rows)

    write_csv("nodes.csv", [(i, key, 1) for i, key in enumerate(ids)])
    write_csv("edges.csv", [(0, 1, "R1", 1, 0), (1, 3, "R1", 2, 0)])
    proofs = []
    for seq, (a, b) in enumerate([(0, 2), (2, 3)], start=3):
        hop = {"subject": ids[a], "object": ids[b], "predicate": ACTIVITY, "sign": 1}
        proof = {
            "id": f"proof-{seq}",
            "kind": "edge",
            "stance": "supports",
            "context": {"species": HUMAN},
            "edges": [hop],
            "primary_knowledge_source": "infores:constructed",
            "supporting_url": "https://example.org/fixture",
        }
        proofs.append(
            (
                a,
                b,
                "R1",
                seq,
                0,
                proof["id"],
                "edge:" + local_verifier.edge_key([hop]),
                json.dumps(proof),
            )
        )
    write_csv("proofs.csv", proofs)

    db = FullSQLite(tmp_path, tmp_path / "graph.sqlite")
    db.load(tmp_path)
    vectors = []

    def encode(texts):
        vectors.extend(texts)
        return [[1, 0] if "BLUE" in text or text.startswith("How") else [0, 1] for text in texts]

    opts = dict(snapshot=db.snapshot(), model_revision="fixture", dimension=2, encode=encode)
    path = tmp_path / "relations.sqlite"
    build_rrs_index(path, iter_rrs_sqlite_edges(db), **opts)
    ranker = RRSPathRanker(path, **opts)
    verify = partial(
        verify_text,
        store=db,
        snapshot=db.digest,
        entities=EntityIndex(labels),
        extract=rule_extract,
        prefer_exact=True,
    )
    ranked = ranker.bind_verifier(verify, path_search=db.paths)
    request = {"text": "How does ALPHA affect OMEGA?", "context": {"species": HUMAN}}
    with pytest.raises(ValueError, match="text"):
        ranked({})
    before = verify(request, path_search=db.paths)["candidates"]
    after = ranked(request)
    assert after["candidates"]["paths"] == before["paths"][::-1]
    assert after["candidates"]["evidence_checks"] == before["evidence_checks"][::-1]
    supported, unsigned = after["candidates"]["evidence_checks"]
    assert supported["status"] == "edges_supported" and not supported["whole_chain_supported"]
    assert unsigned["status"] == "candidate_only" and len(unsigned["missing_hops"]) == 2
    other_context = {**request, "context": {"species": HUMAN, "cell_line": "constructed"}}
    original_checks = verify(other_context, path_search=db.paths)["candidates"]["evidence_checks"]
    reranked_checks = ranked(other_context)["candidates"]["evidence_checks"]
    assert reranked_checks == original_checks[::-1]
    assert all(not check["whole_chain_supported"] for check in reranked_checks)
    claim = {**request, "text": "ALPHA activates BLUE."}
    calls = len(vectors)
    assert ranked(claim) == verify(claim, path_search=db.paths)
    assert len(vectors) == calls

    # Run the unmodified HTTP handler and stdio MCP provider on loopback.
    started = Queue()
    real_server = local_verifier.ThreadingHTTPServer

    def capture_server(*args, **kwargs):
        http = real_server(*args, **kwargs)
        started.put(http)
        return http

    monkeypatch.setattr(local_verifier, "ThreadingHTTPServer", capture_server)
    worker = Thread(
        target=local_verifier.serve,
        args=(None, 0),
        kwargs={"verify_input_text": ranked},
        daemon=True,
    )
    worker.start()
    http = started.get(timeout=5)

    async def call():
        params = mcp.StdioServerParameters(
            command=sys.executable,
            args=[str(root / "alphadiana/bio/kg_verify_mcp.py"), "--port", str(http.server_port)],
        )
        async with stdio_client(params) as streams, mcp.ClientSession(*streams) as client:
            await client.initialize()
            assert [t.name for t in (await client.list_tools()).tools] == ["bio_kg_verify"]
            response = await client.call_tool("bio_kg_verify", request)
            assert not response.isError and response.content[0].text == render_verification_report(
                after
            )

    try:
        asyncio.run(call())
    finally:
        http.shutdown()
        worker.join(timeout=5)
        db.reader.close()
