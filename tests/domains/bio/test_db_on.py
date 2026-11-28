"""Regression checks for append accounting and reconstruction; not live acceptance."""

from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from alphaapollo.domains.bio.db_on.episode import Episode
from alphaapollo.domains.bio.db_on.evidence import read_episode, reduce_matrix
from alphaapollo.domains.bio.db_on.inputs import sha


@pytest.fixture
def cell():
    ids = ["A", "B", "C", "D"]
    bank = {
        "state_features": np.array([[1.0, 2.0], [3.0, 1.0], [2.0, 4.0], [0.0, 0.0]]),
        "state_available": np.array([True, True, True, False]),
        "database_features": np.array([[1.0, 0.0], [0.0, 2.0], [2.0, 1.0], [0.0, 0.0]]),
        "database_available": np.array([True, True, True, False]),
    }
    head = {
        "state_coefficients": np.array([[1.0, -1.0], [2.0, 1.0]]),
        "state_intercept": np.array([0.2, 0.3]),
        "database_coefficients": np.array([[1.0, 1.0], [0.3, 0.4]]),
        "database_intercept": np.array([0.4, 0.1]),
    }
    value = SimpleNamespace(
        bank=bank,
        heads={1: head},
        hallmarks=["H1", "H2"],
        weights={1: 0.2},
        rows={g: i for i, g in enumerate(ids)},
        features=["F1", "F2"],
        binding=SimpleNamespace(checkpoint_sha256="c" * 64),
    )
    value.problem = lambda split, hallmark: {
        "cell_line": "K562",
        "official_split": split,
        "hallmark": hallmark,
        "candidate_ids": ids,
    }
    return value


def live_shape_append(cell, genes, seed, folder):
    # Small deterministic matrices exercise QC/reconstruction only; no model claim.
    labels = ["non-targeting"] * 64 + [g for g in genes for _ in range(64)]
    values = np.vstack(
        [np.zeros((64, 2))] + [np.tile([4.0 + i, 1.0], (64, 1)) for i in range(len(genes))]
    ).astype("float32")
    data = ad.AnnData(
        X=values, obs=pd.DataFrame({"gene": labels}), var=pd.DataFrame(index=cell.features)
    )
    data.obsm["X_hvg"] = values
    path = folder / "raw.h5ad"
    data.write_h5ad(path)
    return reduce_matrix(path, cell, genes), {
        "predicted_cells": str(path),
        "raw_sha256": sha(path),
        "checkpoint_sha256": cell.binding.checkpoint_sha256,
    }


def test_count_weighted_merge_and_raw_reconstruction(cell, tmp_path):
    episode = Episode(cell, 1, "H1", tmp_path / "episode", live_shape_append)
    before = episode.x[0].copy()
    episode.call("query_database", [])
    episode.call("state_predict", ["A"])
    np.testing.assert_array_equal(episode.x[0], (before + [4.0, 1.0]) / 2)
    episode.call("finalize", [])
    np.testing.assert_array_equal(read_episode(cell, 1, "H1", episode.output), episode.ranking())


def test_failed_append_keeps_attempt_seed_and_successful_index(cell, tmp_path):
    seeds = []

    def append(*args):
        seeds.append(args[2])
        if len(seeds) == 1:
            raise RuntimeError("STATE failed before producing a matrix")
        return live_shape_append(*args)

    episode = Episode(cell, 1, "H1", tmp_path / "episode", append)
    episode.call("query_database", [])
    with pytest.raises(RuntimeError, match="STATE failed"):
        episode.call("state_predict", ["A"])
    episode.call("state_predict", ["A"])
    episode.call("finalize", [])
    assert seeds[0] != seeds[1] and episode.accepted_calls == [2]
    np.testing.assert_array_equal(read_episode(cell, 1, "H1", episode.output), episode.ranking())


@pytest.mark.parametrize("action", ["query_database", "state_predict"])
def test_finalize_requires_both_sources(cell, tmp_path, action):
    episode = Episode(cell, 1, "H1", tmp_path / "episode", live_shape_append)
    episode.call(action, ["A"] if action == "state_predict" else [])
    with pytest.raises(ValueError, match="complete a QC-passing STATE append"):
        episode.call("finalize", [])


@pytest.mark.parametrize("genes", [[], ["A", "A"], ["D"], ["TRAIN"], ["A"] * 6])
def test_append_rejects_invalid_or_unsupported_candidates(cell, tmp_path, genes):
    episode = Episode(cell, 1, "H1", tmp_path / "episode", live_shape_append)
    with pytest.raises(ValueError):
        episode.call("state_predict", genes)
    assert episode.calls == 0


def test_three_append_budget_includes_initial_64_cells(cell, tmp_path):
    episode = Episode(cell, 1, "H1", tmp_path / "episode", live_shape_append)
    for _ in range(3):
        episode.call("state_predict", ["A"])
    assert episode.cells[0] == 256
    with pytest.raises(ValueError, match="budget exhausted"):
        episode.call("state_predict", ["A"])


def test_reconstruction_rejects_changed_raw_matrix(cell, tmp_path):
    episode = Episode(cell, 1, "H1", tmp_path / "episode", live_shape_append)
    episode.call("query_database", [])
    episode.call("state_predict", ["A"])
    episode.call("finalize", [])
    with (episode.output / "append-1/raw.h5ad").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="raw matrix changed"):
        read_episode(cell, 1, "H1", episode.output)


@pytest.mark.parametrize("name", ["K562", "RPE1"])
@pytest.mark.parametrize("finalize", [True, False])
def test_terminal_session_preserves_cancellation_and_shared_episode(
    cell, tmp_path, monkeypatch, name, finalize
):
    import json
    import threading
    from contextlib import ExitStack
    from urllib.request import Request, urlopen

    import alphaapollo.domains.bio.db_on.runtime as module
    from alphaapollo.reasoning.agents.external_agent_runtime import ExternalRunOutcome

    original_problem = cell.problem
    cell.problem = lambda split, hallmark: {**original_problem(split, hallmark), "cell_line": name}
    runtime = module.DBOnRuntime.__new__(module.DBOnRuntime)
    runtime.path = tmp_path / "deployment.yaml"
    runtime.path.write_text("{}")
    runtime.config = SimpleNamespace(
        model="qwen-gateway/qwen3.8-27b-fp8", timeout_s=720, max_tool_attempts=12
    )
    runtime.provider = "qwen-gateway"
    runtime.cells = {name: cell}
    runtime.settings = {
        "compaction": {"enabled": False},
        "retry": {"enabled": False, "maxRetries": 3, "provider": {"maxRetries": 2}},
    }
    runtime.models = {}
    runtime.compaction = runtime.settings["compaction"]
    runtime.stack, runtime.workers, runtime.episodes = ExitStack(), {}, {}
    runtime.lock, runtime.token = threading.Lock(), "unit-only-token"
    runtime.server, runtime.closed = None, False
    runtime._worker = lambda *args: None
    runtime._append = live_shape_append
    monkeypatch.setattr(module, "probe_pi_cli_version", lambda: "1.5.0")
    observed = []

    class Session:
        def run(self, task, *, workspace, cancel):
            episode = next(iter(runtime.episodes.values()))
            observed.append(episode)
            route = next(iter(runtime.episodes))
            url = f"http://127.0.0.1:{runtime.server.server_port}{route}"

            def action(action, candidates=None):
                body = json.dumps({"action": action, "candidates": candidates or []}).encode()
                request = Request(url, body, {"Authorization": "Bearer " + runtime.token})
                with urlopen(request, timeout=5) as response:
                    result = json.load(response)
                assert "error" not in result
                return result

            action("query_database")
            action("state_predict", ["A"])
            if finalize:
                assert action("finalize")["final"] is True
                assert cancel.wait(2)
            return ExternalRunOutcome(
                final_text="",
                termination_reason="cancelled",
                provider_metadata={
                    "identity_consistent": True,
                    "provider": "qwen-gateway",
                    "model": "qwen3.8-27b-fp8",
                },
            )

        def close(self):
            pass

    monkeypatch.setattr(module, "session_factory", lambda *args: Session)
    output = tmp_path / "run"
    with runtime:
        if finalize:
            result = runtime.run(cell=name, split=1, hallmark="H1", output=output)
            assert result["append_calls"] == 1
        else:
            with pytest.raises(ValueError, match="did not finalize"):
                runtime.run(cell=name, split=1, hallmark="H1", output=output)
            assert len(observed) == 2 and observed[0] is observed[1]
            assert observed[0].successes == 2 and not observed[0].final
    staged = json.loads((output / "pi-agent/settings.json").read_text())
    assert staged["retry"]["enabled"] == (name != "K562")
    if name != "K562":
        assert staged["retry"]["maxRetries"] == 1
        assert staged["retry"]["provider"]["maxRetries"] == 0
    trajectory = list((output / "trajectory").glob("workflow-step-*.json"))
    assert trajectory and all("cancelled" in path.read_text() for path in trajectory)


@pytest.mark.parametrize("response_failure", [None, "headers", "body"])
@pytest.mark.parametrize("action", ["finalize", "query_database", "invalid"])
def test_terminal_cancellation_survives_response_failure(cell, tmp_path, action, response_failure):
    import io
    import json
    import threading

    from alphaapollo.domains.bio.db_on.runtime import _Handler

    episode = Episode(cell, 1, "H1", tmp_path / "episode", live_shape_append)
    episode.call("query_database", [])
    episode.call("state_predict", ["A"])
    episode.lock, episode.attempts = threading.Lock(), 0
    episode.terminal = threading.Event()
    owner = SimpleNamespace(
        token="unit-only-token",
        episodes={"/test": episode},
        config=SimpleNamespace(max_tool_attempts=12),
    )

    class Output(io.BytesIO):
        def write(self, payload):
            if response_failure == "body":
                raise BrokenPipeError("response body disconnected")
            return super().write(payload)

    def end_headers():
        if response_failure == "headers":
            raise BrokenPipeError("response headers disconnected")

    body = json.dumps({"action": action}).encode()
    handler = _Handler.__new__(_Handler)
    handler.server = SimpleNamespace(owner=owner)
    handler.path = "/test"
    handler.headers = {
        "Authorization": "Bearer " + owner.token,
        "Content-Length": str(len(body)),
    }
    handler.rfile, handler.wfile = io.BytesIO(body), Output()
    handler.send_response = lambda *_: None
    handler.send_header = lambda *_: None
    handler.end_headers = end_headers
    if response_failure:
        with pytest.raises(BrokenPipeError, match=f"response {response_failure} disconnected"):
            handler.do_POST()
    else:
        handler.do_POST()
        result = json.loads(handler.wfile.getvalue())
        assert result.get("final", False) is (action == "finalize")
        assert ("error" in result) is (action == "invalid")
    assert episode.attempts == 1
    assert episode.final is (action == "finalize")
    assert episode.terminal.is_set() is episode.final
    if episode.final:
        np.testing.assert_array_equal(
            read_episode(cell, 1, "H1", episode.output), episode.ranking()
        )
    if action == "invalid":
        error = json.loads((episode.output / "tool-errors.jsonl").read_text())
        assert error == {"type": "ValueError", "message": "unknown action"}
