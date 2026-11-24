"""Optional local reranking between RRS directed path search and evidence checks."""

from __future__ import annotations

import json
import os
import sqlite3
import struct
import tempfile
from contextlib import closing
from itertools import islice
from pathlib import Path
from threading import Lock

from .graphrag import _unit_vector, rank_relationships


def _identity(row):
    fields = ("source", "id", "subject", "predicate", "object")
    values = tuple(row[key] for key in fields)
    if not all(isinstance(value, str) and value.strip() for value in values):
        raise ValueError("RRS edges require source, ID, subject, predicate and object")
    return values


def _vector(values, dimension):
    # RRS encoders may return a NumPy row instead of a list.
    if hasattr(values, "tolist"):
        values = values.tolist()
    elif isinstance(values, tuple):
        values = list(values)
    return _unit_vector(values, dimension)


def iter_rrs_sqlite_edges(store):
    """Stream FullSQLite rows through RRS's own ID, predicate and source mapping."""
    with store.connection() as db:
        cursor = db.execute(
            """SELECT e.seq,e.source,e.predicate,s.id,o.id,p.id FROM edges e
               JOIN nodes s ON s.node=e.subject JOIN nodes o ON o.node=e.object
               LEFT JOIN proofs p ON p.seq=e.seq ORDER BY e.seq"""
        )
        for seq, source, predicate, subject, obj, proof in cursor:
            yield store.path_record(seq, source, f"R{predicate}", subject, obj, proof)


def build_rrs_index(path, rows, *, snapshot, model_revision, dimension, encode, names=None):
    """Build an immutable local index from RRS path records or a streaming record export.

    encode(texts) uses an operator-provided offline encoder. names optionally
    maps canonical entity IDs to the display labels used by the local linker.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if (
        not snapshot
        or not model_revision
        or type(dimension) is not int
        or not 1 <= dimension <= 8192
    ):
        raise ValueError("invalid RRS index identity or dimension")
    names = names or {}
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
    try:
        with closing(sqlite3.connect(temporary)) as db:
            db.execute("CREATE TABLE metadata (snapshot TEXT, model TEXT, dimension INTEGER)")
            db.execute("INSERT INTO metadata VALUES (?,?,?)", (snapshot, model_revision, dimension))
            db.execute("""CREATE TABLE edges (
                source TEXT, id TEXT, subject TEXT, predicate TEXT, object TEXT,
                vector BLOB NOT NULL,
                PRIMARY KEY(source,id)) WITHOUT ROWID""")
            rows = iter(rows)
            while batch := list(islice(rows, 128)):
                pending = {}
                for row in batch:
                    source, ident, subject, predicate, obj = _identity(row)
                    key = (source, ident)
                    triple = (subject, predicate, obj)
                    previous = (
                        pending.get(key)
                        or db.execute(
                            "SELECT subject,predicate,object FROM edges WHERE source=? AND id=?",
                            key,
                        ).fetchone()
                    )
                    if previous is None:
                        pending[key] = triple
                    elif previous != triple:
                        raise ValueError("conflicting RRS source/edge ID")
                if not pending:
                    continue
                texts = [
                    f"{names.get(a, a)} {predicate} {names.get(b, b)}"
                    for a, predicate, b in pending.values()
                ]
                for (key, triple), vector in zip(pending.items(), encode(texts), strict=True):
                    blob = struct.pack(f"<{dimension}f", *_vector(vector, dimension))
                    db.execute("INSERT INTO edges VALUES (?,?,?,?,?,?)", (*key, *triple, blob))
            db.commit()
        temporary.chmod(0o400)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class RRSPathRanker:
    """Permute original complete paths before the RRS verifier attaches evidence."""

    def __init__(self, path, *, snapshot, model_revision, dimension, encode):
        self.uri = Path(path).resolve().as_uri() + "?mode=ro&immutable=1"
        self.identity = (snapshot, model_revision, dimension)
        self.dimension = dimension
        self.encode = encode
        self._encoder_lock = Lock()
        with closing(self._open()) as db:
            self._check_identity(db)

    def _open(self):
        return sqlite3.connect(self.uri, uri=True)

    def _check_identity(self, db):
        if db.execute("SELECT snapshot,model,dimension FROM metadata").fetchall() != [
            self.identity
        ]:
            raise ValueError("RRS snapshot or encoder does not match the relationship index")

    def bind_verifier(self, verify_text, *, path_search):
        """Adapt a configured Diana verify_text callable for use by RRS serve()."""

        def verify(request):
            def search(*args, **kwargs):
                candidates = path_search(*args, **kwargs)
                return self.rank(request["text"], candidates)

            return verify_text(request, path_search=search)

        return verify

    def rank(self, question, candidates):
        if "evidence_checks" in candidates:
            raise ValueError("rank open paths before evidence checks")
        paths = candidates["paths"]
        if len(paths) < 2:
            return candidates
        edges, vectors, routes = {}, {}, []
        with closing(self._open()) as db:
            self._check_identity(db)
            for route in paths:
                keys = []
                for hop in route:
                    source, ident, a, predicate, b = _identity(hop)
                    key = json.dumps([source, ident], ensure_ascii=False, separators=(",", ":"))
                    edge = {"subject": a, "relation": predicate, "object": b}
                    if key in edges:
                        if edge != edges[key]:
                            raise ValueError("conflicting RRS candidate edge identity")
                    else:
                        edges[key] = edge
                        row = db.execute(
                            "SELECT subject,predicate,object,vector FROM edges "
                            "WHERE source=? AND id=?",
                            (source, ident),
                        ).fetchone()
                        if row is not None:
                            if row[:3] != (a, predicate, b):
                                raise ValueError(
                                    "RRS candidate differs from indexed directed record"
                                )
                            vectors[key] = _vector(
                                struct.unpack(f"<{self.dimension}f", row[3]), self.dimension
                            )
                    keys.append(key)
                routes.append(keys)
        # Keep uncovered candidates in their original slots, including their
        # opportunity to be verified. Missing vectors never count as negative evidence.
        slots = [i for i, keys in enumerate(routes) if keys and all(k in vectors for k in keys)]
        if len(slots) < 2:
            return candidates
        with self._encoder_lock:
            (question_vector,) = self.encode([question])
        q = _vector(question_vector, self.dimension)
        covered = {k for i in slots for k in routes[i]}
        weights = {k: sum(a * b for a, b in zip(q, vectors[k], strict=True)) for k in covered}
        if len(set(weights.values())) == 1:
            return candidates
        roots = {paths[i][0]["subject"] for i in slots}
        order = rank_relationships(edges, roots, weights)
        positions = {key: pos for pos, key in enumerate(order)}

        def priority(i):
            ranks = [positions.get(key, len(order)) for key in routes[i]]
            return max(ranks), sum(ranks) / len(ranks)

        result = list(paths)
        for dst, src in zip(slots, sorted(slots, key=priority), strict=True):
            result[dst] = paths[src]
        return {**candidates, "paths": result}
