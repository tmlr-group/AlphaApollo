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
