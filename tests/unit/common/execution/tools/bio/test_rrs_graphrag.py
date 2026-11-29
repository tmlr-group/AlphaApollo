"""Contract with RRS FullSQLite.paths: change presentation order only."""

from __future__ import annotations

from copy import deepcopy

import pytest

pytest.importorskip("graphrag")
from alphaapollo.domains.bio.tools.rrs_graphrag import RRSPathRanker, build_rrs_index


def hop(ident, a, b, source):
    return {"id": ident, "source": source, "subject": a, "predicate": "related", "object": b}


def encode(texts):
    return [[1, 0] if "Blue" in text else [0, 1] for text in texts]


def test_directed_candidates_are_only_permuted(tmp_path):
    first = [
        hop("proof-a", "A", "Red", "infores:a"),
        hop("rrs:000000000002", "Red", "Z", "infores:b"),
    ]
    second = [hop("proof-a", "A", "Blue", "infores:b"), hop("proof-b", "Blue", "Z", "infores:b")]
    unknown = [hop("unindexed", "A", "Z", "infores:c")]
    candidates = {"paths": [first, unknown, second], "limit_reached": True}
    original = deepcopy(candidates)
    opts = dict(snapshot="local-snapshot", model_revision="fixture", dimension=2, encode=encode)
    path = tmp_path / "relations.sqlite"
    build_rrs_index(path, [*first, *second, *first], **opts)
    ranker = RRSPathRanker(path, **opts)

    def search(start, target, hops, predicates):
        assert (start, target, hops, predicates) == ("A", "Z", 3, {"related"})
        return candidates

    ranked = ranker.rank("prefer Blue", search("A", "Z", 3, {"related"}))
    assert ranked == {"paths": [second, unknown, first], "limit_reached": True}
    assert all(a is b for a, b in zip(ranked["paths"], [second, unknown, first], strict=True))
    assert candidates == original
    assert ranker.rank("q", {"paths": []})["paths"] == []
    with pytest.raises(ValueError, match="before evidence"):
        ranker.rank("q", {**candidates, "evidence_checks": []})
    with pytest.raises(ValueError, match="snapshot or encoder"):
        RRSPathRanker(path, **{**opts, "snapshot": "other"})
    first[0]["subject"], first[0]["object"] = first[0]["object"], first[0]["subject"]
    with pytest.raises(ValueError, match="indexed directed record"):
        ranker.rank("q", candidates)


def test_inconsistent_id_does_not_publish_index(tmp_path):
    path = tmp_path / "index.sqlite"
    with pytest.raises(ValueError, match="conflicting RRS"):
        build_rrs_index(
            path,
            [hop("id", "A", "B", "s"), hop("id", "B", "A", "s")],
            snapshot="s",
            model_revision="test",
            dimension=2,
            encode=encode,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("invalid", [["1", "0"], [True, False], "10"])
def test_malformed_encoder_output_cannot_publish_an_index(tmp_path, invalid):
    path = tmp_path / "relations.sqlite"
    with pytest.raises(ValueError):
        build_rrs_index(
            path,
            [hop("p", "A", "B", "source")],
            snapshot="s",
            model_revision="m",
            dimension=2,
            encode=lambda _: [invalid],
        )
    assert not list(tmp_path.iterdir())
