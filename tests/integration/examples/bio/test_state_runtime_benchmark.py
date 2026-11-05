"""The engineering load generator models dependent calls within agent episodes."""

from types import SimpleNamespace

from examples.bio import benchmark_state_runtime as benchmark


def test_agent_purchases_share_store_and_session_but_keep_distinct_call_ids(tmp_path, monkeypatch):
    seen = []

    class Runtime:
        def __init__(self, *, profile, settings, **kwargs):
            self.profile = profile
            self.manifest = {"mode": settings.mode}

        def start(self):
            return self

        def close(self):
            pass

    class Predictor:
        def __init__(self, *, artifact_store, seed, **kwargs):
            self.store, self.seed = artifact_store, seed
            self.basal_artifact = object()

        def __call__(self, *, candidate_ids, request, context, **kwargs):
            seen.append((self.store.root, request.call_id, context.session_id))
            return SimpleNamespace(
                names=candidate_ids,
                seed=self.seed,
                data={"effects": {name: float(index) for index, name in enumerate(candidate_ids)}},
            )

    monkeypatch.setattr(benchmark, "ResidentStateRuntime", Runtime)
    monkeypatch.setattr(benchmark, "SandboxedVCPredictor", Predictor)
    monkeypatch.setattr(
        benchmark, "fingerprint", lambda _, prediction: (prediction.names, prediction.seed)
    )
    binding = SimpleNamespace(
        image_reference="native",
        checkpoint_sha256="a" * 64,
        model_spec_digest="b" * 64,
        runtime_binding=SimpleNamespace(tool_contract_version="1"),
    )
    args = SimpleNamespace(
        out=tmp_path,
        optimized_image="optimized",
        basal=tmp_path / "basal",
        candidates=tmp_path / "candidates",
        repeats=1,
        agents=2,
    )
    candidates = [f"G{i}" for i in range(100)]
    result = benchmark.benchmark_gpu(args, "7", binding, candidates)
    assert result["status"] == "passed"
    for mode in ("resident", "resident_graph"):
        for agent in range(2):
            calls = [
                row
                for row in seen
                if row[0].parent.name == mode and row[1].startswith(f"agent-0-{agent}-")
            ]
            assert len(calls) == 3
            assert len({row[0] for row in calls}) == len({row[2] for row in calls}) == 1
            assert len({row[1] for row in calls}) == 3
        serial = [
            row for row in seen if row[0].parent.name == mode and row[1].startswith("serial-0-")
        ]
        assert len(serial) == 100 and len({row[0] for row in serial}) == 1
