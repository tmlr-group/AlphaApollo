import json
from types import SimpleNamespace

import numpy as np
import pytest

from examples.bio.frozen_ranking import capture_database


def test_public_database_features_exclude_outcomes_and_retain_provider_status() -> None:
    tables = {
        "pubmed": [
            {
                "status": "matched",
                "records": [
                    {"title": "Perturb-HD"},
                    {"title": "Example cell-line resource"},
                ],
            },
            {"status": "unavailable"},
            {"status": "unavailable"},
        ],
        "go": [
            {"status": "unavailable"},
            {"status": "unavailable"},
            {"status": "no_match", "records": []},
        ],
    }
    features, available, names, excluded = capture_database.encode_database_features(
        ["A", "B", "C"], tables, {"n_features": 8, "alternate_sign": False}
    )
    assert excluded == 1
    assert names[8:] == [
        "has_curated_record:pubmed",
        "has_curated_record:go",
        "log1p_curated_record_count:pubmed",
        "log1p_curated_record_count:go",
        "provider_unavailable:pubmed",
        "provider_unavailable:go",
    ]
    np.testing.assert_array_equal(available, [True, False, True])
    np.testing.assert_allclose(
        features[:, 8:], [[1, 0, np.log(2), 0, 0, 1], [0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 1, 0]]
    )


def test_public_database_capture_retries_existing_journals_after_a_fix(tmp_path, monkeypatch):
    member = SimpleNamespace(perturbation="TP53")
    split = SimpleNamespace(digest="fixture", members=[member])
    monkeypatch.setattr(capture_database, "load_k562_splits", lambda _: {"split-1": split})
    queries = []

    def query(retriever, gene):
        (source,) = retriever.active_sources
        rate = retriever.config.sources[source].requests_per_second
        queries.append((source, rate))
        row = {"source": source, "candidate_id": gene}
        if source == "pubmed" and rate == 1.0:
            return {**row, "status": "unavailable", "error": "http_429"}
        return {**row, "status": "matched", "records": [{"title": "Example curated record"}]}

    def interrupt(_seconds):
        raise InterruptedError("stop before the follow-up pass")

    monkeypatch.setattr(capture_database, "_retrieve", query)
    monkeypatch.setattr(capture_database, "time", SimpleNamespace(sleep=interrupt))
    out = tmp_path / "capture"
    with pytest.raises(InterruptedError, match="follow-up pass"):
        capture_database.capture(tmp_path, out)

    receipt = out / "capture.json"
    first_pass = json.loads(receipt.read_text(encoding="utf-8"))
    first_pass["producer_sha256"] = "0" * 64
    receipt.write_text(json.dumps(first_pass), encoding="utf-8")
    queries.clear()

    cooldowns = []
    monkeypatch.setattr(capture_database, "time", SimpleNamespace(sleep=cooldowns.append))
    output = capture_database.capture(tmp_path, out, resume=True)
    assert output.is_file()
    assert len(cooldowns) == 1
    assert queries == [("pubmed", 0.05)]
    completion = json.loads((out / "completion.json").read_text(encoding="utf-8"))
    assert completion["status_counts"]["pubmed"] == {"matched": 1}
    assert completion["producer_sha256"] != first_pass["producer_sha256"]
