import concurrent.futures
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import runner


def test_independent_rounds_inherit_frozen_code_and_feedback(tmp_path):
    fast_done = threading.Event()
    seen = []
    lock = threading.Lock()
    config = {"rounds": 10}

    def generate(config, work, folder, prompt):
        n = int(folder.name.split("-")[1])
        task = work.parent.name
        if task == "slow" and n == 1:
            assert fast_done.wait(10), "fast task must finish without a batch barrier"
        if n > 1:
            assert (work / "main.py").read_text() == f"{task}:{n - 1}"
            assert f"{task}:{n - 1}" in prompt
            assert "Official feedback:" in prompt
        (work / "main.py").write_text(f"{task}:{n}")
        return {"seconds": 1, "turns": 2}

    def evaluate(config, task, source, folder, generation):
        assert (folder / "candidate.py").read_text() == source
        with lock:
            seen.append((task.task_id, folder.name))
        if task.task_id == "fast" and folder.name == "round-10":
            fast_done.set()
        return {
            "correct": False,
            "score": 0,
            "metadata": {
                "flashinfer": {
                    "category": "candidate_format_error",
                    "scorable": False,
                    "candidate_error": "bad code",
                }
            },
        }

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        jobs = [
            pool.submit(
                runner.run_task,
                config,
                tmp_path,
                SimpleNamespace(task_id=t, problem="implement"),
                generate,
                evaluate,
            )
            for t in ["fast", "slow"]
        ]
        results = [job.result() for job in jobs]
    assert len(seen) == 20
    assert all(len(r["rounds"]) == 10 and r["official_report_coverage"] == 0 for r in results)
    assert all(r["selected_round"] == 1 for r in results)


def test_infrastructure_failure_preserves_candidate_and_stops_task(tmp_path):
    def generate(config, work, folder, prompt):
        (work / "main.py").write_text("original")
        return {"seconds": 0}

    def evaluate(*args):
        raise RuntimeError("GPU lost")

    with pytest.raises(RuntimeError, match="GPU lost"):
        runner.run_task(
            {"rounds": 10}, tmp_path, SimpleNamespace(task_id="t", problem="p"), generate, evaluate
        )
    assert (tmp_path / "t/round-01/candidate.py").read_text() == "original"
    assert not (tmp_path / "t/round-02").exists()
    assert json.loads((tmp_path / "t/status.json").read_text())["stage"] == "blocked"


def test_config_uses_diana_native_runtime_policy():
    from alphadiana.harness._native.deploy.bridge import validate_pi_runtime_settings

    config = json.loads((Path(__file__).parent / "config.json").read_text())
    assert config["pi"]["max_turns"] == 128
    assert config["rounds"] == 10
    assert config["pi"]["context_window"] == 131072
    validate_pi_runtime_settings(config["pi"]["runtime_settings"], config["pi"])


def test_native_budget_abort_sentinel_is_not_a_generated_turn():
    def response(extra_turn=False, tokens=0):
        messages = [{"role": "assistant", "stopReason": "toolUse"}] * (128 + extra_turn)
        messages.append(
            {
                "role": "assistant",
                "stopReason": "error",
                "content": [],
                "errorMessage": "This operation was aborted",
                "usage": {
                    k: tokens for k in ("input", "output", "cacheRead", "cacheWrite", "totalTokens")
                },
            }
        )
        return {
            "finish_reason": "length",
            "response_json": {
                "turn_budget": {
                    "max_turns": 128,
                    "completed_turns": 128,
                    "termination_reason": "max_turns",
                },
                "native_events": [{"type": "message_end", "message": m} for m in messages],
            },
        }

    result = runner.generation_summary(response(), 128, 10)
    assert result["turns"] == 128 and result["budget_abort_sentinel"]
    with pytest.raises(RuntimeError):
        runner.generation_summary(response(extra_turn=True), 128, 10)
    with pytest.raises(RuntimeError):
        runner.generation_summary(response(tokens=1), 128, 10)
    bad = response()
    bad["response_json"].pop("turn_budget")
    with pytest.raises(RuntimeError):
        runner.generation_summary(bad, 128, 10)


def test_global_stop_reaches_each_seed_at_the_next_round(tmp_path, monkeypatch):
    from alphaapollo.domains.software import flashinfer

    config = {
        "run_id": "stop-test",
        "rounds": 3,
        "tasks": 1,
        "concurrency": 1,
        "output_directory": str(tmp_path / "run"),
        "data": {},
        "seeds": [0, 1],
        "pi": {"runtime_settings": {"sampling": {"seed": 0}}},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(runner.sys, "argv", ["runner.py", str(path)])
    monkeypatch.setattr(
        flashinfer, "load_tasks", lambda _: [SimpleNamespace(task_id="t", problem="p")]
    )
    original = runner.run_task
    generated = []

    def generate(config, work, folder, prompt):
        generated.append((config["run_id"], folder.name))
        (work / "main.py").write_text("candidate")
        (tmp_path / "run/STOP").touch()
        return {"seconds": 0}

    def evaluate(*_):
        return {
            "correct": False,
            "score": 0,
            "metadata": {
                "flashinfer": {
                    "category": "candidate_format_error",
                    "scorable": False,
                }
            },
        }

    def run_task(*args, **kwargs):
        return original(*args, generate_fn=generate, evaluate_fn=evaluate, **kwargs)

    monkeypatch.setattr(runner, "run_task", run_task)
    with pytest.raises(SystemExit):
        runner.main()
    assert generated == [("stop-test/seed-0", "round-01")]
    assert json.loads((tmp_path / "run/seed-0/t/status.json").read_text())["completed"] == 1
    assert json.loads((tmp_path / "run/seed-1/t/status.json").read_text())["completed"] == 0


def test_bounded_history_reduces_context_without_skipping_attempts_or_scoring(tmp_path):
    from prompt_profile import PROFILE, TIMING

    task = SimpleNamespace(
        task_id="t",
        problem="p",
        metadata={
            "flashinfer": {
                "definition": {"name": "kernel", "inputs": {"x": {"dtype": "float32"}}},
            }
        },
    )
    prompts, evaluations = {}, []

    def generate(config, work, folder, prompt):
        number = int(folder.name.split("-")[1])
        prompts[(config["run_id"], number)] = prompt
        # Deliberately repeated source must still consume a generated/scored round.
        (work / "main.py").write_text("def run(): return 1\n" + "# retained source\n" * 100)
        return {"seconds": 1, "turns": 1}

    def evaluate(config, task, source, folder, generation):
        number = int(folder.name.split("-")[1])
        evaluations.append((config["run_id"], number))
        return {
            "correct": True,
            "score": 1,
            "metadata": {
                "flashinfer": {
                    "category": "scored",
                    "scorable": True,
                    "workloads": [{"status": "PASSED", "speedup_factor": 1 / number}],
                }
            },
        }

    summaries = []
    for run_id, extra in [("full", {}), ("bounded", {"history_window": 2})]:
        root = tmp_path / run_id
        root.mkdir()
        summaries.append(
            runner.run_task(
                {
                    "run_id": run_id,
                    "rounds": 8,
                    "prompt_profile": PROFILE,
                    "timing_protocol": TIMING,
                    **extra,
                },
                root,
                task,
                generate,
                evaluate,
            )
        )
    assert len(evaluations) == 16
    assert all(s["selected_round"] == 1 and len(s["rounds"]) == 8 for s in summaries)
    assert all(r["unchanged_from_parent"] for r in summaries[1]["rounds"][1:])
    assert len(prompts[("bounded", 8)]) < len(prompts[("full", 8)])
    assert prompts[("bounded", 1)] == prompts[("full", 1)]
    provenance = json.loads((tmp_path / "bounded/t/round-08/input.json").read_text())
    assert provenance["history_rounds"] == [1, 6, 7]
    assert (tmp_path / "bounded/t/round-02/candidate.py").exists()
    assert "### 1-th attempt:" in prompts[("bounded", 8)]
    assert "### 2-th attempt:" not in prompts[("bounded", 8)]
    assert "### 7-th attempt:" in prompts[("bounded", 8)]
