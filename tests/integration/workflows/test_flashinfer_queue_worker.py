"""The reference worker answers run.py's queue in the format the chain consumes."""

import fcntl
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fcntl", reason="FlashInfer requires Linux file locking")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/software"))
from flashinfer_bench.pipeline.pi import evaluate, summarize
from flashinfer_bench.tools.evaluation import queue_worker

sys.path.pop(0)

SOURCE = "def run(x):\n    return x\n"
BINDING = {"definition": {"name": "k"}, "workloads": [{"uuid": "w"}], "stage": "full"}
TIMING = {"warmup_runs": 3, "iterations": 100, "num_trials": 5}
DEFAULTS = {
    "timeout_seconds": 300,
    "warmup_runs": None,
    "iterations": None,
    "num_trials": None,
    "atol": None,
    "rtol": None,
    "required_matched_ratio": None,
}


class Config:
    """The subset of flashinfer-bench's BenchmarkConfig the worker touches."""

    def __init__(self, values):
        self.values = dict(values)

    def model_dump(self, mode):
        return dict(self.values)

    @classmethod
    def model_validate(cls, values):
        return cls(values)


class FakeScorer:
    honor_settings = True
    nonfinite = False

    def setup(self, config):
        assert config == {"allow_execution": True}

    def validate_task(self, task):
        assert task.metadata["flashinfer"]["workloads"] == [{"uuid": "w"}]
        self._runtime = getattr(self, "_runtime", None) or SimpleNamespace(config=Config(DEFAULTS))

    def score(self, task, response):
        assert response.answer == SOURCE
        used = self._runtime.config.values if self.honor_settings else DEFAULTS
        response.workspace_file_contents["flashinfer/traces.json"] = "[]"
        report = {
            "category": "scored",
            "scorable": True,
            "official_config": dict(used),
            "resolved_eval_config": {k: used[k] for k in DEFAULTS if k != "timeout_seconds"},
            "workloads": [{"status": "PASSED", "speedup_factor": 2.0}],
        }
        if self.nonfinite:
            report["max_relative_error"] = float("nan")
        return SimpleNamespace(correct=True, score=1.0, metadata={"flashinfer": report})

    def teardown(self):
        pass


def chain_task(**binding):
    flashinfer = {**BINDING, "prompt_version": "apollo", "prompt_sha256": "x", **binding}
    return SimpleNamespace(task_id="k", metadata={"flashinfer": flashinfer})


def run_round(tmp_path, task, scorer=FakeScorer, **config):
    tasks = {"k": SimpleNamespace(task_id="k", metadata={"flashinfer": dict(BINDING)})}
    worker = threading.Thread(
        target=queue_worker.serve,
        args=(tmp_path / "queue", tasks, scorer),
        kwargs={"max_jobs": 1, "poll_seconds": 0.01},
    )
    worker.start()
    folder = tmp_path / "round-01"
    folder.mkdir()
    config = {"run_id": "fixture", "queue_directory": str(tmp_path / "queue"), **config}
    try:
        return evaluate(config, task, SOURCE, folder, {"seconds": 1.0}), folder
    finally:
        worker.join(timeout=30)


def test_requested_timing_is_applied_and_recorded(tmp_path):
    result, folder = run_round(
        tmp_path,
        chain_task(),
        timing_protocol=TIMING,
        evidence_encoding="ieee754_nonfinite_strings_v1",
    )
    report = result["metadata"]["flashinfer"]
    assert report["resolved_eval_config"] | TIMING == report["resolved_eval_config"]
    assert report["official_config"]["timeout_seconds"] == 60
    policy = report["evaluation_policy"]
    assert policy["applied"] == {"timeout_seconds": 60, **TIMING}
    assert policy["previous"]["timeout_seconds"] == 300
    assert (folder / "traces.json").read_text() == "[]"
    record = summarize(result, folder)
    assert record["official_valid"] is True and record["search_reward"] == 2.0


def test_settings_the_evaluator_did_not_use_are_blocked(tmp_path):
    class Ignoring(FakeScorer):
        honor_settings = False

    with pytest.raises(RuntimeError, match="GPU evaluation blocked"):
        run_round(tmp_path, chain_task(), Ignoring, timing_protocol=TIMING)
    answer = json.loads(next((tmp_path / "queue/outbox").glob("*.json")).read_text())
    assert answer["status"] == "blocked" and "Evaluator ran with" in answer["error"]


@pytest.mark.parametrize(
    "config",
    [
        {"timing_protocol": {"warmup_runs": 3, "iterations": 100}},
        {"timing_protocol": {**TIMING, "iterations": True}},
        {"numerical_protocol": {"atol": "0.1"}},
        {"evidence_encoding": "raw"},
    ],
)
def test_unsupported_protocol_is_blocked_not_scored(tmp_path, config):
    with pytest.raises(RuntimeError, match="GPU evaluation blocked"):
        run_round(tmp_path, chain_task(), **config)


def test_numerical_protocol_and_nonfinite_evidence(tmp_path):
    class NonFinite(FakeScorer):
        nonfinite = True

    numerical = {"atol": 0.0625, "rtol": 0.01, "required_matched_ratio": 1.0}
    result, _ = run_round(
        tmp_path,
        chain_task(),
        NonFinite,
        numerical_protocol=numerical,
        evidence_encoding="ieee754_nonfinite_strings_v1",
    )
    report = result["metadata"]["flashinfer"]
    assert report["max_relative_error"] == "NaN"
    assert report["evaluation_policy"]["applied"] == {"timeout_seconds": 60, **numerical}


def test_changed_task_binding_is_blocked_not_scored(tmp_path):
    with pytest.raises(RuntimeError, match="GPU evaluation blocked"):
        run_round(tmp_path, chain_task(workloads=[{"uuid": "other"}]))


def test_one_worker_per_queue(tmp_path):
    (tmp_path / "queue").mkdir()
    with (tmp_path / "queue/worker.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Another worker"):
            queue_worker.serve(tmp_path / "queue", {}, FakeScorer, max_jobs=0)


class FormatError(FakeScorer):
    """Diana's early return: the evaluator never ran, so no configuration is reported."""

    def score(self, task, response):
        report = {"category": "candidate_format_error", "candidate_error": "Missing run"}
        return SimpleNamespace(correct=False, score=0.0, metadata={"flashinfer": report})


def test_format_error_is_returned_for_revision_not_blocked(tmp_path):
    result, folder = run_round(tmp_path, chain_task(), FormatError, timing_protocol=TIMING)
    policy = result["metadata"]["flashinfer"]["evaluation_policy"]
    assert policy["status"] == "not_executed" and "applied" not in policy
    record = summarize(result, folder)
    assert record["official_valid"] is False
    assert record["feedback"]["failure_kind"] == "candidate_format_error"


def test_incomplete_evaluation_still_requires_the_settings(tmp_path):
    class Incomplete(FakeScorer):
        def score(self, task, response):
            report = {"category": "incomplete_evaluation", "scorable": False}
            return SimpleNamespace(correct=None, score=None, metadata={"flashinfer": report})

    with pytest.raises(RuntimeError, match="GPU evaluation blocked"):
        run_round(tmp_path, chain_task(), Incomplete, timing_protocol=TIMING)


def test_unserializable_result_is_answered_and_the_task_stays_frozen(tmp_path):
    class Unserializable(FakeScorer):
        def score(self, task, response):
            result = super().score(task, response)
            result.metadata["flashinfer"]["extra"] = {1, 2}
            return result

    tasks = {"k": SimpleNamespace(task_id="k", metadata={"flashinfer": dict(BINDING)})}
    queue = tmp_path / "queue"
    (queue / "inbox").mkdir(parents=True)
    job = {
        "task_id": "k",
        "answer": SOURCE,
        "wall_time_sec": 1.0,
        "metadata": chain_task().metadata,
    }
    for name in ("a.json", "b.json"):
        (queue / "inbox" / name).write_text(json.dumps(job))
    queue_worker.serve(queue, tasks, Unserializable, max_jobs=2, poll_seconds=0.01)
    for name in ("a.json", "b.json"):
        answer = json.loads((queue / "outbox" / name).read_text())
        assert answer["status"] == "blocked" and "TypeError" in answer["error"]
    assert tasks["k"].metadata == {"flashinfer": BINDING}


@pytest.mark.parametrize(
    "extra",
    [{"official_config": DEFAULTS}, {"scorable": True}, {"correct": True}],
)
def test_format_error_label_alone_does_not_skip_the_settings_check(tmp_path, extra):
    class Mislabelled(FakeScorer):
        def score(self, task, response):
            report = {"category": "candidate_format_error", "candidate_error": "x"}
            report.update({k: v for k, v in extra.items() if k != "correct"})
            correct = extra.get("correct", False)
            return SimpleNamespace(correct=correct, score=0.0, metadata={"flashinfer": report})

    with pytest.raises(RuntimeError, match="GPU evaluation blocked"):
        run_round(tmp_path, chain_task(), Mislabelled, timing_protocol=TIMING)


def test_evaluator_exception_is_reported_not_a_settings_diff(tmp_path):
    class Raising(FakeScorer):
        def score(self, task, response):
            report = {
                "category": "infrastructure_or_adapter",
                "exception_type": "RuntimeError",
                "exception": "CUDA driver unavailable",
                "scorable": False,
            }
            return SimpleNamespace(correct=None, score=None, metadata={"flashinfer": report})

    with pytest.raises(RuntimeError, match="GPU evaluation blocked"):
        run_round(tmp_path, chain_task(), Raising, timing_protocol=TIMING)
    answer = json.loads(next((tmp_path / "queue/outbox").glob("*.json")).read_text())
    assert "CUDA driver unavailable" in answer["error"]
    assert "Evaluator ran with" not in answer["error"]


def test_queue_deadline_stops_waiting_for_an_unanswered_request(tmp_path):
    folder = tmp_path / "round-01"
    folder.mkdir()
    config = {
        "run_id": "fixture",
        "queue_directory": str(tmp_path / "queue"),
        "queue_timeout_s": 0.2,
    }
    with pytest.raises(TimeoutError, match="No evaluator answer"):
        evaluate(config, chain_task(), SOURCE, folder, {"seconds": 1.0})
    assert list((tmp_path / "queue/inbox").glob("*.json"))


@pytest.mark.parametrize("timeout", [float("nan"), float("inf")])
def test_queue_deadline_rejects_nonfinite_values_before_waiting(tmp_path, monkeypatch, timeout):
    from flashinfer_bench.pipeline import storage

    def must_not_wait(_):
        pytest.fail("invalid deadline reached the wait loop")

    monkeypatch.setattr(storage.time, "sleep", must_not_wait)
    with pytest.raises(ValueError, match="queue_timeout_s"):
        storage.wait_for_answer(tmp_path / "answer.json", timeout)


def test_queue_deadline_does_not_sleep_for_the_entire_poll_interval(tmp_path):
    from flashinfer_bench.pipeline.storage import wait_for_answer

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="No evaluator answer"):
        wait_for_answer(tmp_path / "answer.json", timeout_s=0.02)
    assert time.monotonic() - started < 1.0


def test_queue_without_deadline_keeps_waiting_for_the_answer(tmp_path, monkeypatch):
    from flashinfer_bench.pipeline import storage

    answer = tmp_path / "answer.json"
    waits = []

    def publish_after_wait(delay):
        waits.append(delay)
        answer.write_text("{}")

    monkeypatch.setattr(storage.time, "sleep", publish_after_wait)
    storage.wait_for_answer(answer, timeout_s=None)
    assert waits == [3.0]
    assert answer.read_text() == "{}"


@pytest.mark.parametrize(
    "timeout", [float("nan"), float("inf"), 0, -1, True, "5", 10**400, -(10**400)]
)
def test_invalid_queue_timeouts_are_rejected_at_load(tmp_path, timeout):
    from flashinfer_bench.pipeline.storage import wait_for_answer

    with pytest.raises(ValueError, match="queue_timeout_s"):
        wait_for_answer(tmp_path / "missing.json", timeout, poll_s=0.01)
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/software"))
    try:
        import importlib

        run = importlib.import_module("flashinfer_bench.run")
    finally:
        sys.path.pop(0)
    config = {"agent": "pi", "settings": {"rounds": 1, "queue_timeout_s": timeout}}
    with pytest.raises(ValueError, match="queue_timeout_s"):
        run.execute(config, {}, tmp_path / "out")


def test_direct_queue_deadline_keeps_the_request_queued(tmp_path):
    from flashinfer_bench.pipeline import direct

    folder = tmp_path / "round-01"
    folder.mkdir()
    config = {"queue_directory": str(tmp_path / "queue"), "queue_timeout_s": 0.2}
    (tmp_path / "queue/inbox").mkdir(parents=True)
    with pytest.raises(TimeoutError, match="No evaluator answer"):
        direct.score(config, {"task_id": "k", "answer": SOURCE}, folder)
    assert len(list((tmp_path / "queue/inbox").glob("*.json"))) == 1
