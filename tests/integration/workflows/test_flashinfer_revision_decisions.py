"""Actual Jev compiler and revision loop; model/GPU execution are controlled fixtures."""

import hashlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fcntl", reason="FlashInfer revision loop requires Linux file locking")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/software"))

from flashinfer_bench.pipeline import run_chain
from flashinfer_bench.pipeline.jev import JevAdapter, run_adaptive
from flashinfer_bench.workflow.round_decisions import best_index, choose, round_manifest

from alphaapollo.workflows import decisions
from alphaapollo.workflows.config import ConfigError

sys.path.pop(0)


@pytest.fixture
def config(tmp_path):
    return dict(
        run_id="adaptive-test",
        rounds=4,
        model="qwen3.8-27b-fp8",
        provider="test",
        thinking="medium",
        context_limit=131072,
        max_turns=3,
        sampling={"temperature": 1, "seed": 0},
        system="Implement a GPU kernel.",
        workspace_root=str(tmp_path / "work"),
        reuse_session=False,
    )


@pytest.fixture
def task():
    return SimpleNamespace(
        task_id="private-id",
        problem="Add two arrays.",
        metadata={"flashinfer": {"secret": "private-workloads"}},
    )


def record(n, source, reward, correct=True):
    return dict(
        round=n,
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        official_valid=correct,
        search_reward=reward,
        feedback=dict(
            all_workloads_correct=correct,
            category="scored",
            error_summaries=["private-stack"],
            workload_metrics=["private-input"],
        ),
    )


def server(monkeypatch, selected=None, invalid=False):
    calls = []

    def request(req, timeout):
        p = json.loads(req.data)
        calls.append(p)
        key, q = next(iter(p["questions"].items()))
        node = key.rsplit("_", 1)[0]
        answer = (selected or {}).get(node, next(iter(q["criteria"])))
        if invalid:
            answer = "not_allowed"
        return io.BytesIO(
            json.dumps(
                dict(model=p["model"], answers={key: dict(type="choice", choice=answer)})
            ).encode()
        )

    monkeypatch.setattr(decisions, "urlopen", request)
    return calls


@pytest.mark.parametrize("focus", ["baseline", "redesign"])
def test_initial_menu_and_redaction(config, task, tmp_path, monkeypatch, focus):
    calls = server(monkeypatch, {"focus": focus})
    c = choose(
        config,
        task,
        [],
        tmp_path / "decision",
        model=config["model"],
        endpoint="http://host/v1/systemone",
    )
    assert c["choices"]["focus"] == focus
    assert c["choices"]["session"] == "fresh"
    assert c["history_rounds"] == [] and c["parent_round"] is None
    assert len(calls) == 1
    assert "private-id" not in json.dumps(calls)
    assert "private-workloads" not in json.dumps(calls)


@pytest.mark.parametrize(
    "selection",
    [
        {"parent": "best", "context": "recent_best", "focus": "optimize"},
        {"parent": "latest", "context": "full", "session": "retained"},
        {"action": "stop"},
    ],
)
def test_feedback_bound_choices(config, task, tmp_path, monkeypatch, selection):
    calls = server(monkeypatch, selection)
    records = [record(1, "a", 2), record(2, "b", 1), record(3, "c", 0, False)]
    c = choose(
        config,
        task,
        records,
        tmp_path / "decision",
        model=config["model"],
        endpoint="http://host/v1/systemone",
    )
    if selection.get("action") == "stop":
        assert len(calls) == 1 and set(c["choices"]) == {"solver", "action"}
    elif selection.get("parent") == "best":
        assert c["parent_round"] == 1 and c["choices"]["session"] == "fresh"
    else:
        assert c["choices"]["session"] == "retained"
    assert "private-stack" not in json.dumps(calls)
    assert "private-input" not in json.dumps(calls)
    assert '"round": 3' in calls[0]["state"]["constraints"][-1]


def test_failure_no_retry(config, task, tmp_path, monkeypatch):
    calls = server(monkeypatch, invalid=True)
    with pytest.raises(ConfigError):
        choose(
            config,
            task,
            [],
            tmp_path / "decision",
            model=config["model"],
            endpoint="http://host/v1/systemone",
        )
    assert len(calls) == 1
    assert (tmp_path / "decision/selection/response-000.json").exists()


def test_menu_removes_inapplicable_actions(config, tmp_path):
    records = [record(1, "a", 0, False), record(2, "b", 0, False)]
    m = round_manifest(config, config["model"], tmp_path / "public", tmp_path / "out", records)
    nodes = {n["id"]: n for n in m["nodes"]}
    assert [o["id"] for o in nodes["action"]["options"]] == ["continue"]
    assert [o["id"] for o in nodes["parent"]["options"]] == ["latest"]
    assert best_index([record(1, "a", 2), record(2, "b", 2)]) == 0
    with pytest.raises(ValueError, match="No generation"):
        round_manifest(config, config["model"], "p", "o", records * 2)


@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize("ncu_available", [False, True])
def test_controlled_chain_restores_parent_resets_session_and_stops(
    config, task, tmp_path, monkeypatch, profile, ncu_available
):
    config["ncu_config"] = "ncu.json" if ncu_available else None
    if profile:
        from flashinfer_bench.pipeline.prompts.profile import PROFILE, TIMING

        config.update(prompt_profile=PROFILE, timing_protocol=TIMING)
        task.metadata["flashinfer"]["definition"] = {"inputs": {"x": {"dtype": "float32"}}}
    selections = {
        1: {"focus": "baseline"},
        2: {"action": "continue", "session": "retained"},
        3: {"action": "continue", "parent": "best", "focus": "optimize"},
        4: {"action": "stop"},
    }

    def chooser(c, t, records, folder, **kwargs):
        server(monkeypatch, selections[len(records) + 1])
        return choose(c, t, records, folder, **kwargs)

    runtimes, requests, restored = [], [], []

    class Runtime:
        def __init__(self, config):
            self.closed = False
            runtimes.append(self)

        def run_batch(self, batch):
            request = batch[0]
            requests.append(request)
            path = adapter.workspace / "main.py"
            restored.append(path.read_text() if path.exists() else None)
            return [
                SimpleNamespace(termination_reason="final", final_text=f"source-{len(requests)}")
            ]

        def close(self):
            self.closed = True

    adapter = JevAdapter(
        config,
        task,
        decision_directory=tmp_path / "decisions",
        decision_options=dict(model=config["model"], endpoint="http://host/v1/systemone"),
        runtime_factory=Runtime,
        chooser=chooser,
        evaluate_fn=lambda c, t, s, f, g: {},
    )
    adapter.generate = lambda request, folder: (
        Runtime.run_batch(adapter.runtime, [request])[0].final_text,
        {},
    )
    adapter.evaluate = lambda source, folder, gen: {}
    adapter.record = lambda source, gen, result, folder: {
        k: v
        for k, v in record(
            len(requests), source, [2, 0, 3][len(requests) - 1], len(requests) != 2
        ).items()
        if k not in ("round", "source_sha256")
    }
    run_chain(adapter, tmp_path / "policy")
    assert len(requests) == 3 and len(runtimes) == 2
    assert all(r.closed for r in runtimes)
    assert restored == [None, "source-1", "source-1"]
    assert all(
        ("NCU profiling is unavailable" in r.prompt) == (not ncu_available) for r in requests
    )
    assert ("private-input" in requests[1].prompt) == profile
    assert adapter.records[0]["feedback"]["workload_metrics"] == ["private-input"]
    if profile:
        assert "source-1" in requests[1].prompt
    else:
        assert "Official feedback" in requests[1].prompt
        assert task.problem not in requests[1].prompt
        assert "source-1" not in requests[1].prompt
        assert task.problem in requests[2].prompt
    assert all(text in requests[2].prompt for text in ("source-1", "source-2"))
    status = json.loads((tmp_path / "policy/status.json").read_text())
    assert status["rounds"] == 3 and status["best_round"] == 3 and status["stopped_by_jev"]
    assert not (tmp_path / "policy/round-04/candidate.py").exists()


def test_recent_best_excludes_middle_attempt_without_mutating_records(
    config, task, tmp_path, monkeypatch
):
    config["rounds"] = 5
    records = [
        record(1, "best", 4),
        record(2, "middle", 1),
        record(3, "recent", 2),
        record(4, "latest", 0, False),
    ]
    frozen = json.dumps(records, sort_keys=True)
    server(monkeypatch, {"parent": "best", "context": "recent_best", "focus": "optimize"})
    selected = choose(
        config,
        task,
        records,
        tmp_path / "decision",
        model=config["model"],
        endpoint="http://host/v1/systemone",
    )
    assert selected["parent_round"] == 1
    assert selected["history_rounds"] == [1, 3, 4]
    assert selected["choices"]["session"] == "fresh"
    assert json.dumps(records, sort_keys=True) == frozen


def test_operator_stop_during_decision_prevents_generation(config, task, tmp_path, monkeypatch):
    policy = tmp_path / "policy"

    def chooser(c, t, records, folder, **kwargs):
        server(monkeypatch)
        result = choose(c, t, records, folder, **kwargs)
        (policy / "STOP").touch()
        return result

    adapter = JevAdapter(
        config,
        task,
        decision_directory=tmp_path / "decisions",
        decision_options=dict(model=config["model"], endpoint="http://host/v1/systemone"),
        chooser=chooser,
        runtime_factory=lambda config: pytest.fail("Runtime must not start after STOP"),
    )
    with pytest.raises(RuntimeError, match="Operator requested stop"):
        run_chain(adapter, policy)


def test_invalid_prompt_profile_fails_before_evidence_or_model_call(
    config, task, tmp_path, monkeypatch
):
    config["prompt_profile"] = "misspelled-profile"
    calls = server(monkeypatch)
    output = tmp_path / "adaptive"
    with pytest.raises(ValueError, match="prompt profile"):
        run_adaptive(
            config, vars(task), output, model=config["model"], endpoint="http://host/v1/systemone"
        )
    assert calls == []
    assert not output.exists()


def test_missing_triton_host_tool_stops_before_another_revision(config, task, tmp_path):
    """A real pilot's missing ldconfig must not spend another model round."""
    from alphaapollo.reasoning.agents.agent_runtime import AgentResult

    calls = []

    def chooser(c, t, records, folder, **kwargs):
        calls.append(len(records))
        return dict(
            choices=dict(action="continue", session="fresh", focus="baseline", context="full"),
            parent_round=None,
            history_rounds=[],
        )

    class Runtime:
        closed = False

        def run_batch(self, batch):
            return [AgentResult(task_id=batch[0].task_id, final_text="frozen-source")]

        def close(self):
            self.closed = True

    runtime = Runtime()

    def evaluate(c, t, source, folder, generation):
        trace = dict(
            evaluation=dict(
                status="RUNTIME_ERROR",
                log="FileNotFoundError: [Errno 2] No such file or directory: '/sbin/ldconfig'",
            )
        )
        (folder / "traces.json").write_text(json.dumps([trace]))
        return dict(
            correct=None,
            score=None,
            metadata=dict(
                flashinfer=dict(
                    scorable=False,
                    category="incomplete_evaluation",
                    expected_workloads=1,
                    observed_traces=1,
                    trace_errors=[],
                    counts={"unclassified_execution_failure": 1},
                    workloads=[
                        dict(status="RUNTIME_ERROR", category="unclassified_execution_failure")
                    ],
                )
            ),
        )

    adapter = JevAdapter(
        config,
        task,
        decision_directory=tmp_path / "decisions",
        decision_options={},
        chooser=chooser,
        runtime_factory=lambda c: runtime,
        evaluate_fn=evaluate,
    )
    policy = tmp_path / "policy"
    with pytest.raises(RuntimeError, match="Infrastructure failure"):
        run_chain(adapter, policy)
    assert calls == [0] and adapter.records == [] and runtime.closed
    assert (policy / "round-01/candidate.py").read_text() == "frozen-source"
    assert (policy / "round-01/traces.json").exists()
    assert not (policy / "round-01/result.json").exists()
    assert not (policy / "round-02").exists()
    assert json.loads((policy / "status.json").read_text())["status"] == "failed"


def test_numerical_feedback_preserves_error_magnitudes_and_raw_evidence(tmp_path):
    from flashinfer_bench.pipeline.pi import summarize

    traces = [
        dict(
            workload={"inputs": "private-inputs"},
            evaluation=dict(
                status="INCORRECT_NUMERICAL",
                correctness={"max_absolute_error": absolute, "max_relative_error": relative},
            ),
        )
        for absolute, relative in ((0.125, 3352.2), (0.125, 1452636.75), (None, None))
    ]
    path = tmp_path / "traces.json"
    path.write_text(json.dumps(traces))
    original = path.read_bytes()
    report = dict(
        scorable=True,
        category="scored",
        counts={"passed": 22, "candidate_incorrect": 3},
        workloads=[dict(status="INCORRECT_NUMERICAL") for _ in range(3)],
        resolved_eval_config=dict(atol=0.01, rtol=0.01, required_matched_ratio=None),
    )
    result = summarize(dict(correct=False, score=0, metadata=dict(flashinfer=report)), tmp_path)
    assert result["feedback"]["numerical_errors"] == dict(
        workloads=3, max_absolute_error=0.125, max_relative_error=1452636.75
    )
    assert result["feedback"]["numerical_tolerance"] == dict(atol=0.01, rtol=0.01)
    assert result["official_valid"] is True and result["search_reward"] == 0
    assert "private-inputs" not in json.dumps(result)
    assert path.read_bytes() == original


def test_candidate_type_error_remains_repair_feedback(tmp_path):
    from flashinfer_bench.pipeline.pi import summarize

    trace = dict(evaluation=dict(status="RUNTIME_ERROR", log="TypeError: unsupported operand"))
    (tmp_path / "traces.json").write_text(json.dumps([trace]))
    report = dict(
        scorable=False,
        category="incomplete_evaluation",
        expected_workloads=1,
        observed_traces=1,
        trace_errors=[],
        counts={"unclassified_execution_failure": 1},
        workloads=[dict(status="RUNTIME_ERROR", category="unclassified_execution_failure")],
    )
    result = summarize(dict(correct=None, score=None, metadata=dict(flashinfer=report)), tmp_path)
    assert result["official_score"] is None and result["official_valid"] is False
    assert result["feedback"]["error_summaries"] == ["TypeError: unsupported operand"]


@pytest.mark.parametrize("infrastructure", [False, True])
def test_triton_shared_memory_exhaustion_feedback_preserves_failure(tmp_path, infrastructure):
    from flashinfer_bench.pipeline.pi import summarize

    log = (
        'File "/private/evaluator.py", line 8\nprivate_inputs = hidden\n'
        "triton.runtime.errors.OutOfResources: out of resource: shared memory, "
        "Required: 221184, Hardware limit: 166912. "
        "Reducing block sizes or `num_stages` may help.\nprivate-tail\n"
    )
    if infrastructure:
        log += "CUDA error: out of memory\n"
    traces = [dict(evaluation=dict(status="RUNTIME_ERROR", log=log)) for _ in range(2)]
    path = tmp_path / "traces.json"
    path.write_text(json.dumps(traces))
    original = path.read_bytes()
    report = dict(
        scorable=False,
        category="incomplete_evaluation",
        expected_workloads=2,
        observed_traces=2,
        trace_errors=[],
        counts={"unclassified_execution_failure": 2},
        workloads=[dict(status="RUNTIME_ERROR", category="unclassified_execution_failure")] * 2,
    )
    official = dict(correct=None, score=None, metadata=dict(flashinfer=report))
    original_official = json.dumps(official)
    if infrastructure:
        with pytest.raises(RuntimeError, match="Infrastructure failure retained"):
            summarize(official, tmp_path)
    else:
        result = summarize(official, tmp_path)
        assert result["feedback"]["error_summaries"] == [
            "Triton OutOfResources: shared memory requires 221184 bytes; hardware limit is "
            "166912 bytes. Reduce block sizes or num_stages."
        ]
        assert result["official_valid"] is False and result["official_score"] is None
        assert result["search_reward"] == 0
        assert result["feedback"]["counts"] == {"unclassified_execution_failure": 2}
        assert "private" not in json.dumps(result)
    assert json.dumps(official) == original_official and path.read_bytes() == original


def test_compiler_expression_is_bound_to_frozen_source_without_private_stack(tmp_path):
    from flashinfer_bench.pipeline.pi import summarize

    expression = "a = tl.load(a_ptrs, mask=a_mask, other=0.0)"
    source = "import triton\n\ndef kernel():\n    " + expression + "\n"
    (tmp_path / "candidate.py").write_text(source)
    log = (
        'File "/private/evaluator.py", line 8\nprivate_inputs = hidden\n'
        "triton.compiler.errors.CompilationError: at 39:16:\n"
        "    " + expression + "\n        ^\n"
        "Cannot make_shape_compatible: incompatible dimensions at index 1: 64 and 16\n"
    )
    traces = [
        dict(evaluation=dict(status="RUNTIME_ERROR", log=text))
        for text in (log, log, log.replace(expression, "private_inputs = hidden"))
    ]
    path = tmp_path / "traces.json"
    path.write_text(json.dumps(traces))
    original = path.read_bytes()
    report = dict(
        scorable=False,
        category="incomplete_evaluation",
        expected_workloads=3,
        observed_traces=3,
        trace_errors=[],
        counts={"unclassified_execution_failure": 3},
        workloads=[dict(status="RUNTIME_ERROR") for _ in traces],
    )
    result = summarize(dict(correct=None, score=None, metadata=dict(flashinfer=report)), tmp_path)
    assert result["feedback"]["candidate_error_locations"] == [
        {"source_lines": [4], "expression": expression}
    ]
    assert result["official_valid"] is False and result["official_score"] is None
    assert "private_inputs" not in json.dumps(result) and "/private/" not in json.dumps(result)
    assert path.read_bytes() == original
    assert (tmp_path / "candidate.py").read_text() == source


@pytest.mark.parametrize("empty_response", [True, False])
def test_truncated_revision_does_not_rescore_unsubmitted_parent(
    config, task, tmp_path, monkeypatch, empty_response
):
    from alphaapollo.reasoning.agents.agent_runtime import AgentResult

    config["rounds"] = 2
    requests, evaluated = [], []

    def chooser(c, t, records, folder, **kwargs):
        server(monkeypatch, {"action": "continue", **({"session": "retained"} if records else {})})
        return choose(c, t, records, folder, **kwargs)

    class Runtime:
        closed = False

        def run_batch(self, batch):
            requests.append(batch[0])
            if len(requests) == 1:
                return [AgentResult(task_id=batch[0].task_id, final_text="parent-source")]
            assert (adapter.workspace / "main.py").read_text() == "parent-source"
            return [
                AgentResult(
                    task_id=batch[0].task_id,
                    final_text="parent-source" if empty_response else "new-submitted-source",
                    termination_reason="truncated",
                    metadata={"external": {"empty_response": empty_response}},
                )
            ]

        def close(self):
            self.closed = True

    runtime = Runtime()

    def evaluate(c, t, source, folder, generation):
        evaluated.append(source)
        return dict(
            correct=True,
            score=1.0,
            metadata={
                "flashinfer": {
                    "scorable": True,
                    "category": "scored",
                    "counts": {"passed": 1},
                    "workloads": [{"status": "PASSED", "speedup_factor": 1.0}],
                }
            },
        )

    adapter = JevAdapter(
        config,
        task,
        decision_directory=tmp_path / "decisions",
        decision_options=dict(model=config["model"], endpoint="http://host/v1/systemone"),
        chooser=chooser,
        runtime_factory=lambda c: runtime,
        evaluate_fn=evaluate,
    )
    policy = tmp_path / "policy"
    if empty_response:
        with pytest.raises(RuntimeError, match="output budget exhausted without a candidate"):
            run_chain(adapter, policy)
        assert evaluated == ["parent-source"]
        assert not (policy / "round-02/candidate.py").exists()
        assert not (policy / "round-02/result.json").exists()
    else:
        run_chain(adapter, policy)
        assert evaluated == ["parent-source", "new-submitted-source"]
        assert (policy / "round-02/result.json").exists()
    assert len(requests) == 2 and runtime.closed
    assert (policy / "round-02/trajectory.json").exists()
