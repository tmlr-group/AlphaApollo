"""Task-bound access to Diana's curated KG snapshots, shared by function calls and MCP.

Only the trusted operator chooses files and entity mappings. Apollo never guesses
that a task's gene symbol is the same entity as a drug/protein/source-local ID.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


class KnowledgeGraphQueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    candidate_ids: list[str] = Field(min_length=1, max_length=50)
    relations: list[str] = Field(default_factory=list, max_length=50)
    max_hops: int = Field(default=1, ge=1, le=2)
    max_edges: int = Field(default=20, ge=1, le=100)

    @model_validator(mode="after")
    def named_unique(self):
        for values in (self.candidate_ids, self.relations):
            if len(values) != len(set(values)) or any(not v.strip() for v in values):
                raise ValueError("KG candidates and relations must be unique nonblank names")
        return self


class GraphRAGQueryInput(KnowledgeGraphQueryInput):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)
    ] = ""


class KnowledgeGraphQuery:
    """Own one admitted snapshot and a frozen candidate-to-node mapping."""

    def __init__(
        self,
        snapshot,
        *,
        base: Path,
        candidate_nodes: Mapping[str, Sequence[str]],
        max_database_bytes: int = 8 * 1024**3,
        graphrag: Mapping | None = None,
    ):
        # Keep Diana optional for Apollo users who do not enable KG tools.
        try:
            from alphadiana.benchmarks.bio.knowledge_graph import (
                KGFileReference,
                KnowledgeGraphSnapshot,
            )
        except ModuleNotFoundError as exc:
            if exc.name not in {
                "alphadiana.benchmarks",
                "alphadiana.benchmarks.bio",
                "alphadiana.benchmarks.bio.knowledge_graph",
            }:
                raise
            # Older Diana wheels owned the same snapshot API at this path.
            from alphadiana.bio.knowledge_graph import KGFileReference, KnowledgeGraphSnapshot

        if not isinstance(candidate_nodes, Mapping) or not candidate_nodes:
            raise ValueError("KG access requires task candidate bindings")
        bindings = {}
        for candidate, nodes in candidate_nodes.items():
            if (
                not isinstance(candidate, str)
                or not candidate.strip()
                or not isinstance(nodes, (tuple, list))
                or len(nodes) > 10
                or any(not isinstance(n, str) or not n.strip() for n in nodes)
                or len(nodes) != len(set(nodes))
            ):
                raise ValueError(
                    "KG bindings require named candidates and up to 10 unique node IDs"
                )
            bindings[candidate] = tuple(nodes)
        self._bindings = bindings
        self.candidate_ids = frozenset(bindings)
        self._snapshot = KnowledgeGraphSnapshot(
            KGFileReference.model_validate(snapshot),
            base=base,
            max_database_bytes=max_database_bytes,
        )
        self._retrieval = None
        self.input_model = KnowledgeGraphQueryInput
        try:
            nodes = sorted({n for values in bindings.values() for n in values})
            for offset in range(0, len(nodes), 50):
                if self._snapshot.query(nodes[offset : offset + 50], max_edges=1)[
                    "missing_node_ids"
                ]:
                    raise ValueError("KG binding names a node absent from the pinned snapshot")
            if graphrag is not None:
                try:
                    from .graphrag import GraphRAGLocal
                except ModuleNotFoundError as exc:
                    if exc.name == "graphrag":
                        raise ValueError(
                            "install the bio-graphrag extra on Python 3.11–3.13"
                        ) from exc
                    raise
                self._retrieval = GraphRAGLocal(self._snapshot, bindings, graphrag)
                self.input_model = GraphRAGQueryInput
        except BaseException:
            self.close()
            raise

    def close(self):
        try:
            if self._retrieval is not None:
                self._retrieval.close()
        finally:
            self._snapshot.close()

    def query(self, request: KnowledgeGraphQueryInput) -> dict:
        if not set(request.candidate_ids) <= self.candidate_ids:
            raise ValueError("KG candidates must belong to the bound task")
        nodes = sorted({n for c in request.candidate_ids for n in self._bindings[c]})
        if len(nodes) > 50:
            raise ValueError("select fewer candidates: KG query allows at most 50 bound nodes")
        # An all-unmapped request still checks that the resource is open and
        # publishes the same snapshot provenance as every other request.
        question = request.question if isinstance(request, GraphRAGQueryInput) else ""
        if question and self._retrieval is None:
            raise ValueError("GraphRAG queries require the configured retrieval profile")
        result = self._snapshot.query(
            nodes,
            max_hops=request.max_hops,
            max_edges=100 if question else request.max_edges,
            relations=request.relations,
        )
        result.pop("missing_node_ids")
        if question:
            self._retrieval.select(result, nodes, question, request.max_edges)
        incident = {e[k] for e in result["edges"] for k in ("subject", "object")}
        result["candidates"] = [
            {
                "candidate_id": c,
                "node_ids": list(self._bindings[c]),
                "status": (
                    "unmapped"
                    if not self._bindings[c]
                    else "evidence"
                    if incident.intersection(self._bindings[c])
                    else "coverage_limited"
                    if result["truncated"]
                    else "no_match"
                ),
            }
            for c in request.candidate_ids
        ]
        return result


def make_kg_executor(config):
    """Trusted factory for the existing Apollo MCP stdio server (KG only)."""
    from alphaapollo.domains.bio.tools.scientific import BioScientificToolExecutor
    from alphaapollo.tool_execution import ArtifactStore

    required = {"snapshot", "candidate_nodes", "artifact_root"}
    if not required <= set(config) or set(config) - required - {"max_database_bytes", "graphrag"}:
        raise ValueError("KG composition requires snapshot, candidate_nodes and artifact_root")
    store = ArtifactStore(config["artifact_root"])
    backend = KnowledgeGraphQuery(
        config["snapshot"],
        base=Path.cwd(),
        candidate_nodes=config["candidate_nodes"],
        graphrag=config.get("graphrag"),
        max_database_bytes=config.get("max_database_bytes", 8 * 1024**3),
    )
    try:
        return BioScientificToolExecutor(
            artifact_store=store,
            state_predictor=_unavailable,
            benchmark_validator=_unavailable,
            state_revision="disabled",
            benchmark_revision="disabled",
            frozen_candidate_ids=backend.candidate_ids,
            allowed_tool_ids=("bio_kg_query",),
            knowledge_graph=backend,
        )
    except BaseException:
        backend.close()
        raise


def _unavailable(**kwargs):
    raise RuntimeError("KG-only composition has no inference or benchmark capability")
