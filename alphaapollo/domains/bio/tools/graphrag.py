"""Task-scoped relationship retrieval using Microsoft GraphRAG's local context builder."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections import deque
from pathlib import Path
from typing import Literal

from alphacore.storage import read_bytes
from graphrag.data_model.entity import Entity
from graphrag.data_model.relationship import Relationship
from graphrag.query.context_builder.local_context import build_relationship_context
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

INDEX_LIMIT = 64 * 1024**2
PROFILE = "graphrag_local_v1"


class GraphRAGSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    profile: Literal["graphrag_local_v1"]
    index_path: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    api_key_env: str = Field(min_length=1)
    embedding_model: str = Field(min_length=1)
    dimension: int = Field(ge=1, le=8192)


class _ByteBudget:
    """Use UTF-8 bytes as a conservative context budget without fetching a tokenizer."""

    def num_tokens(self, value: str) -> int:
        return len(value.encode("utf-8"))


def _unit_vector(values, dimension):
    if not isinstance(values, list) or len(values) != dimension:
        raise ValueError("GraphRAG embedding dimension mismatch")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
        raise ValueError("GraphRAG embedding contains invalid values")
    length = math.hypot(*values)
    if not math.isfinite(length) or not length:
        raise ValueError("GraphRAG embedding must have finite, nonzero length")
    return [v / length for v in values]


def _client(settings):
    key = os.environ.get(settings.api_key_env)
    if not key:
        raise ValueError("GraphRAG embedding API credential is missing")
    return OpenAI(base_url=settings.base_url, api_key=key, timeout=30.0, max_retries=1)


def _embed(client, settings, texts):
    reply = client.embeddings.create(
        model=settings.embedding_model, input=texts, encoding_format="float"
    )
    if reply.model != settings.embedding_model:
        raise RuntimeError("embedding provider returned an unexpected model revision")
    rows = sorted(reply.data, key=lambda row: row.index)
    if [row.index for row in rows] != list(range(len(texts))):
        raise RuntimeError("embedding provider returned incomplete or duplicate rows")
    try:
        return [_unit_vector(row.embedding, settings.dimension) for row in rows]
    except ValueError as exc:
        raise RuntimeError("embedding provider returned invalid vector data") from exc


def _projection(graph, bindings, settings):
    """Prepare only the granted task subset from the admitted, background-only reader."""
    rows = {}
    roots = sorted({node for nodes in bindings.values() for node in nodes})
    for root in roots:
        pool = graph.query([root], max_hops=2, max_edges=100)
        if pool["missing_node_ids"]:
            raise ValueError("GraphRAG candidate node is absent from the snapshot")
        nodes = {n["node_id"]: n for n in pool["nodes"]}
        for edge in pool["edges"]:
            left, right = (nodes[edge[key]] for key in ("subject", "object"))
            text = (
                f"{left['name']} ({left['kind']}) {edge['relation']} "
                f"{right['name']} ({right['kind']})"
            )
            rows[edge["edge_id"]] = {
                "text": text,
                "subject": edge["subject"],
                "object": edge["object"],
                "source_id": edge["source_id"],
                "relation": edge["relation"],
                "directed": edge["directed"],
                "locator": edge["locator"],
            }
        # Every vector will also occupy at least two serialized bytes per element.
        if len(rows) * settings.dimension * 2 > INDEX_LIMIT:
            raise ValueError("GraphRAG index exceeds the task subset budget")
    return {
        "profile": PROFILE,
        "embedding_model": settings.embedding_model,
        "dimension": settings.dimension,
        "candidate_nodes": {k: list(v) for k, v in bindings.items()},
        "sources": graph.query([])["sources"],
        "edges": rows,
    }


def prepare_index(config):
    """Build once from the same provider config used for serving, outside the tool session."""
    from .knowledge_graph import KnowledgeGraphQuery

    settings = GraphRAGSettings.model_validate(config["graphrag"])
    path = Path(settings.index_path)
    if path.exists():
        raise FileExistsError(path)
    backend = KnowledgeGraphQuery(
        config["snapshot"],
        base=Path.cwd(),
        candidate_nodes=config["candidate_nodes"],
        max_database_bytes=config.get("max_database_bytes", 8 * 1024**3),
    )
    try:
        projection = _projection(backend._snapshot, backend._bindings, settings)
    finally:
        backend.close()
    encoder = json.JSONEncoder(allow_nan=False, separators=(",", ":"))
    keys = sorted(projection["edges"])
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:

            def write(chunk):
                payload = chunk.encode()
                if stream.tell() + len(payload) > INDEX_LIMIT:
                    raise ValueError("GraphRAG index exceeds its byte budget")
                stream.write(payload)

            write('{"projection":')
            for chunk in encoder.iterencode(projection):
                write(chunk)
            write(',"vectors":{')
            with _client(settings) as client:
                for offset in range(0, len(keys), 64):
                    batch = keys[offset : offset + 64]
                    texts = [projection["edges"][k]["text"] for k in batch]
                    vectors = _embed(client, settings, texts)
                    for i, (key, vector) in enumerate(zip(batch, vectors, strict=True)):
                        if offset or i:
                            write(",")
                        write(encoder.encode(key) + ":" + encoder.encode(vector))
            write("}}")
            stream.flush()
            temporary.chmod(0o400)
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _connect_hits(ranked_ids, edges, roots, max_hops, limit):
    """Attach the shortest admissible prefix before each selected relationship."""
    adjacency = {}
    for key, edge in sorted(edges.items()):
        a, b = edge["subject"], edge["object"]
        adjacency.setdefault(a, []).append((key, b))
        adjacency.setdefault(b, []).append((key, a))
    paths = {node: () for node in roots}
    queue = deque(sorted(roots))
    while queue:
        node = queue.popleft()
        if len(paths[node]) >= max_hops - 1:
            continue
        for key, neighbor in adjacency.get(node, ()):
            if neighbor not in paths:
                paths[neighbor] = (*paths[node], key)
                queue.append(neighbor)
    selected = {}
    for key in ranked_ids:
        edge = edges[key]
        prefixes = [paths[n] for n in (edge["subject"], edge["object"]) if n in paths]
        if prefixes:
            path = (*min(prefixes, key=lambda p: (len(p), p)), key)
            if len(selected.keys() | set(path)) <= limit:
                selected.update(dict.fromkeys(path))
    return list(selected)


def rank_relationships(edges, roots, weights):
    """Return evidence IDs selected by the local relationship-context builder."""
    available = sorted(weights)
    if not available:
        return []
    best = min(available, key=lambda k: (-weights[k], k))
    entities = sorted(set(roots) | {edges[best]["subject"], edges[best]["object"]})
    _, table = build_relationship_context(
        selected_entities=[Entity(id=n, short_id=n, title=n) for n in entities],
        relationships=[
            Relationship(
                id=k,
                short_id=k,
                source=edges[k]["subject"],
                target=edges[k]["object"],
                description=edges[k]["relation"],
                weight=weights[k],
            )
            for k in available
        ],
        tokenizer=_ByteBudget(),
        max_context_tokens=32768,
        relationship_ranking_attribute="weight",
        top_k_relationships=len(available),
    )
    return table["id"].tolist() if not table.empty else []


class GraphRAGLocal:
    def __init__(self, graph, bindings, config):
        from alphadiana.bio.content import same_json_values

        self.settings = GraphRAGSettings.model_validate(config)
        path = Path(self.settings.index_path)
        data = json.loads(
            read_bytes(path.parent, path.name, limit=INDEX_LIMIT), object_pairs_hook=_unique_members
        )
        expected = _projection(graph, bindings, self.settings)
        if not same_json_values(data["projection"], expected):
            raise ValueError("GraphRAG index does not match the admitted task projection")
        if data["vectors"].keys() != expected["edges"].keys():
            raise ValueError("GraphRAG index vector membership mismatch")
        self.vectors = {
            k: _unit_vector(v, self.settings.dimension) for k, v in data["vectors"].items()
        }
        self.client = _client(self.settings)

    def close(self):
        self.client.close()

    def select(self, pool, roots, question, limit):
        edges = {e["edge_id"]: e for e in pool["edges"]}
        available = sorted(edges.keys() & self.vectors.keys())
        ranked = []
        if available:
            (q,) = _embed(self.client, self.settings, [question])
            weights = {
                k: sum(x * y for x, y in zip(q, self.vectors[k], strict=True)) for k in available
            }
            hits = rank_relationships(edges, roots, weights)
            ranked = _connect_hits(
                hits, {k: edges[k] for k in available}, roots, pool["max_hops"], limit
            )
        included = set(roots)
        for k in ranked:
            included.update((edges[k]["subject"], edges[k]["object"]))
        pool.update(
            nodes=[n for n in pool["nodes"] if n["node_id"] in included],
            edges=[edges[k] for k in ranked],
            max_edges=limit,
            truncated=pool["truncated"] or len(ranked) < len(edges),
            retrieval={
                "profile": PROFILE,
                "pool_size": len(edges),
                "indexed_edges": len(available),
                "selected_edge_ids": ranked,
            },
        )


def _unique_members(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate GraphRAG index key")
        result[key] = value
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare the task-scoped GraphRAG relationship index."
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    prepare_index(json.loads(args.config.read_text()))
