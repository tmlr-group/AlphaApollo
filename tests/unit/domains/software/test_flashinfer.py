"""Constructed CPU evaluator fixtures; not GPU performance evidence."""

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from alphadiana.data_preprocess.flashinfer import build_manifest

from alphaapollo.domains.software.flashinfer import FlashInferVerifier
from alphaapollo.reasoning.verification import VerificationRequest
from alphaapollo.workflows.config import compose_config_mapping
from alphaapollo.workflows.prepare_flashinfer import prepare

SOURCE = "def run(x):\n    return x\n"
REPO = Path(__file__).resolve().parents[4]


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    (root / "definitions").mkdir(parents=True)
    (root / "workloads").mkdir()
    decisions = {}
    for i in range(10):
        name = f"kernel{i:02}"
        definition = dict(
            name=name,
            op_type="fixture",
            axes={"N": {"type": "var"}},
            inputs={"x": {"shape": ["N"], "dtype": "float32"}},
            outputs={"y": {"shape": ["N"], "dtype": "float32"}},
            reference=SOURCE,
        )
        (root / "definitions" / f"{name}.json").write_text(json.dumps(definition))
        trace = {
            "definition": name,
            "workload": {
                "uuid": f"private-{i}",
                "axes": {"N": 32},
                "inputs": {"x": {"type": "random"}},
            },
        }
        (root / "workloads" / f"{name}.jsonl").write_text(json.dumps(trace))
        decisions[name] = {"status": "eligible", "reason": "constructed CPU fixture"}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            build_manifest(root, dataset_revision="fixture", target_gpu="CPU", decisions=decisions)
        )
    )
    for key, value in {
        "FLASHINFER_DATASET_ROOT": str(root),
        "FLASHINFER_MANIFEST": str(manifest),
        "FLASHINFER_MODEL": "fixture",
        "FLASHINFER_PI_PROVIDER": "fixture",
    }.items():
        monkeypatch.setenv(key, value)
    raw = compose_config_mapping(
        REPO / "alphaapollo/configs/domains/software/flashinfer_bench/iterative.yaml"
    )
    raw["verifiers"]["benchmark"]["options"]["config"]["allow_execution"] = True
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw))
    result = prepare(config, tmp_path / "prepared")
    return yaml.safe_load(result.read_text()), result


def request(verifier, *, source=SOURCE, index=0, step="evaluate", task="kernel00", ref=None):
    return VerificationRequest(
        request_id=f"{task}-{step}-{index}",
        problem=verifier._tasks[task].problem,
        candidate=source,
        candidate_ref=ref or f"{task}-agent-{index}",
        metadata={
            "workflow_input_id": task,
            "workflow_step_id": step,
            "candidate_artifact": {
                "path": "main.py",
                "sha256": hashlib.sha256(source.encode()).hexdigest(),
            },
        },
    )


@pytest.fixture
def runtime(monkeypatch):
    from alphadiana.benchmarks.flashinfer_bench import runtime

    class Runtime:
        calls = []
        outcomes = [2, 1, None, 3]

        def __init__(self, target):
            assert target == "CPU"

        def validate(self, definition, workloads):
            pass

        def evaluate(self, definition, workloads, solution, dataset_root):
            index = len(self.calls)
            self.calls.append(solution)
            speedup = self.outcomes[index % len(self.outcomes)]
            traces = copy.deepcopy(workloads)
            for trace in traces:
                trace["solution"] = solution["name"]
                trace["evaluation"] = {"status": "PASSED" if speedup else "INCORRECT_NUMERICAL"}
                if speedup:
                    trace["evaluation"].update(
                        correctness={},
                        performance={
                            "latency_ms": 1,
                            "reference_latency_ms": speedup,
                            "speedup_factor": speedup,
                        },
                    )
            return {"traces": traces}

    monkeypatch.setattr(runtime, "OfficialRuntime", Runtime)
    return Runtime


def verifier_for(prepared):
    return FlashInferVerifier(prepared[0]["verifiers"]["benchmark"]["options"]["config"])


def test_prepare_public_only_and_refuses_overwrite(prepared):
    raw, path = prepared
    text = Path(raw["dataset"]["path"]).read_text()
    assert "private-" not in text and "dataset_root" not in text and "workloads.json" not in text
    assert raw["execution"]["concurrency"] == 5
    assert raw["execution"]["limit"] == 10
    assert raw["runtimes"]["solver"]["options"]["session"]["timeout_s"] is None
    with pytest.raises(FileExistsError):
        prepare(path.parent.parent / "config.yaml", path.parent)


def test_selects_exact_best_source_not_last(prepared, runtime):
    verifier = verifier_for(prepared)
    results = []
    for i in range(3):
        results.append(
            verifier.verify(request(verifier, index=i, source=SOURCE + f"# round {i}\n"))
        )
    assert results[0].details["score"] == 2
    assert results[2].details["score"] == 0
    assert "private-" not in results[0].feedback
    last = request(verifier, step="finish", source=results[-1].candidate)
    assert verifier.select_candidate_ref(last) == results[0].candidate_ref
    with pytest.raises(ValueError, match="retained source"):
        verifier.verify(last)
    final = verifier.verify(
        replace(last, candidate=results[0].candidate, candidate_ref=results[0].candidate_ref)
    )
    assert final.candidate == results[0].candidate
    assert final.details["official_score"] == 1
    assert final.details["evaluation_rounds"] == 3
    assert len(runtime.calls) == 3  # Finish reuses evidence; no favorable resampling.
    assert len(list(Path(final.details["evidence_directory"]).glob("*.json"))) >= 5
    with pytest.raises(ValueError, match="already finished"):
        verifier.verify(request(verifier, index=4))


def test_budget_digest_and_task_binding(prepared, runtime):
    verifier = verifier_for(prepared)
    bad = request(verifier)
    with pytest.raises(ValueError, match="hash-bound"):
        verifier.verify(replace(bad, candidate=SOURCE + "# changed"))
    with pytest.raises(ValueError, match="prepared FlashInfer"):
        verifier.verify(replace(bad, problem="other problem"))
    for i in range(10):
        verifier.verify(request(verifier, index=i))
    with pytest.raises(ValueError, match="budget exhausted"):
        verifier.verify(request(verifier, index=10))
    raw, _ = prepared
    Path(raw["dataset"]["path"]).write_text("modified")
    with pytest.raises(ValueError, match="digest changed"):
        verifier_for(prepared)


def test_infrastructure_failure_is_not_a_scored_zero(prepared, runtime):
    def fail(*args):
        raise RuntimeError("CUDA fixture unavailable")

    runtime.evaluate = fail
    verifier = verifier_for(prepared)
    result = verifier.verify(request(verifier))
    assert result.verdict == "inconclusive"
    assert result.details["score"] is None
    assert result.details["official_score"] is None
    assert not result.details["valid"]


def test_ten_concurrent_requests_score_serially(prepared, runtime, monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    peak = active = 0
    lock = threading.Lock()
    original = runtime.evaluate

    def evaluate(*args):
        nonlocal peak, active
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.005)
            return original(*args)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(runtime, "evaluate", evaluate)
    verifier = verifier_for(prepared)
    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(
            pool.map(lambda i: verifier.verify(request(verifier, task=f"kernel{i:02}")), range(10))
        )
    assert len(results) == len(runtime.calls) == 10
    assert peak == 1


def test_native_workflow_freezes_files_and_finishes_with_best(prepared, runtime, monkeypatch):
    from alphaapollo.reasoning.agents.external.agents.fake import FakeExternalSession
    from alphaapollo.workflows.main import main

    raw, path = prepared
    assert raw["runtimes"]["solver"]["options"]["reuse_session"] is False
    raw["runtimes"]["solver"]["options"].update(agent="fake", session={})
    path.write_text(yaml.safe_dump(raw))
    original = FakeExternalSession.run
    seen = {}
    sessions = []

    def run(self, task, *, workspace):
        sessions.append(self)
        iteration = seen.get(str(workspace), 0)
        seen[str(workspace)] = iteration + 1
        if iteration:
            previous = SOURCE + f"# round {iteration - 1}\n"
            assert (workspace / "main.py").read_text() == previous
            assert previous in task.prompt
            assert "Official feedback:" in task.prompt
        (workspace / "main.py").write_text(SOURCE + f"# round {iteration}\n")
        return original(self, task, workspace=workspace)

    monkeypatch.setattr(FakeExternalSession, "run", run)
    assert main(["--config", str(path), "--quiet"]) == 0
    assert len(runtime.calls) == 100
    assert len(sessions) == len({id(session) for session in sessions}) == 100
    assert len(seen) == 10 and set(seen.values()) == {10}
    rows = []
    for output in (path.parent / "runs").rglob("workflow_results.jsonl"):
        rows.extend(json.loads(line) for line in output.read_text().splitlines())
    assert len(rows) == 10
    for row in rows:
        assert row["output"]["details"]["final_selection"]
        assert row["output"]["details"]["evaluation_rounds"] == 10
        evidence = Path(row["output"]["details"]["evidence_directory"])
        assert row["output"]["candidate"] == (evidence / "candidate.py").read_text()


def test_zero_revision_budget_prepares_one_shot(prepared):
    raw, path = prepared
    raw["verifiers"]["benchmark"]["options"]["config"]["revision_budget"] = 0
    raw["workflow"]["transitions"][1]["max_iterations"] = 0
    config = path.parent.parent / "one.yaml"
    config.write_text(yaml.safe_dump(raw))
    one = yaml.safe_load(prepare(config, path.parent.parent / "one").read_text())
    assert all(step["id"] != "revise" for step in one["workflow"]["steps"])


def test_no_official_evaluation_cannot_finish(prepared, runtime):
    verifier = verifier_for(prepared)
    bad = request(verifier, source="not python")
    result = verifier.verify(bad)
    assert result.verdict == "inconclusive"
    with pytest.raises(RuntimeError, match="No valid official"):
        verifier.verify(
            replace(
                bad, request_id="finish", metadata={**bad.metadata, "workflow_step_id": "finish"}
            )
        )


def test_prepared_pi_audit_root_is_private_and_constructible(prepared):
    from alphaapollo.reasoning.agents.external.agents.pi import PiSession

    options = prepared[0]["runtimes"]["solver"]["options"]
    audit = Path(options["session"]["audit_directory"])
    assert audit.is_dir() and audit.stat().st_mode & 0o777 == 0o700
    session = PiSession(model=options["model"], **options["session"])
    session.close()


def test_existing_per_task_runner_advances_independently_with_serial_scores(
    prepared, runtime, monkeypatch
):
    import threading
    import time

    from alphaapollo.reasoning.agents.external import FakeExternalSession
    from alphaapollo.workflows.main import main

    raw, path = prepared
    raw["execution"].update(limit=2, concurrency=2)
    raw["runtimes"]["solver"]["options"].update(agent="fake", session={})
    path.write_text(yaml.safe_dump(raw))
    fast_revised = threading.Event()
    seen = {}
    active = maximum = 0
    counter_lock = threading.Lock()
    original_run = FakeExternalSession.run
    original_evaluate = runtime.evaluate

    def generate(self, task, *, workspace):
        iteration = seen.get(str(workspace), 0)
        seen[str(workspace)] = iteration + 1
        if "kernel01" in task.prompt and iteration == 0:
            assert fast_revised.wait(timeout=10), "fast task was held behind a batch barrier"
        if "kernel00" in task.prompt and iteration == 1:
            fast_revised.set()
        (workspace / "main.py").write_text(SOURCE + f"# round {iteration}\n")
        return original_run(self, task, workspace=workspace)

    def evaluate(self, *args, **kwargs):
        nonlocal active, maximum
        with counter_lock:
            active += 1
            maximum = max(maximum, active)
        try:
            time.sleep(0.01)
            return original_evaluate(self, *args, **kwargs)
        finally:
            with counter_lock:
                active -= 1

    monkeypatch.setattr(FakeExternalSession, "run", generate)
    monkeypatch.setattr(runtime, "evaluate", evaluate)
    assert main(["--config", str(path), "--quiet"]) == 0
    assert fast_revised.is_set()
    assert maximum == 1
    assert len(runtime.calls) == 20
    assert sorted(seen.values()) == [10, 10]
    rows = [
        json.loads(line)
        for output in (path.parent / "runs").rglob("workflow_results.jsonl")
        for line in output.read_text().splitlines()
    ]
    assert len(rows) == 2
    assert all(row["output"]["details"]["evaluation_rounds"] == 10 for row in rows)
