"""Exercise the actual round entry point without a model, profiler or GPU."""

import json
from dataclasses import dataclass

import pytest
import run_one


@pytest.mark.parametrize("reuse_session,window", [(False, None), (True, None), (False, 1)])
def test_followup_context_and_cleanup(tmp_path, monkeypatch, reuse_session, window):
    from prompt_profile import PROFILE, TIMING

    task = {
        "task_id": "t",
        "problem": "PUBLIC KERNEL CONTRACT",
        "metadata": {
            "flashinfer": {
                "definition": {"name": "kernel", "inputs": {"x": {"dtype": "float32"}}},
            }
        },
    }
    task_file = tmp_path / "task.json"
    task_file.write_text(json.dumps(task))
    config = {
        "output_directory": str(tmp_path / "run"),
        "task_file": str(task_file),
        "run_id": "context-test",
        "rounds": 4,
        "system": "write main.py",
        "reuse_session": reuse_session,
    }
    if window is not None:
        config.update(history_window=window, prompt_profile=PROFILE, timing_protocol=TIMING)
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(config))
    requests, closed = [], []

    @dataclass
    class Result:
        termination_reason: str = "final"
        final_text: str = "def run(): return 1"

    class Runtime:
        def run_batch(self, batch):
            requests.extend(batch)
            return [Result()]

        def close(self):
            closed.append(True)

    monkeypatch.setattr(run_one.sys, "argv", ["run_one.py", str(config_file)])
    monkeypatch.setattr(run_one, "make_runtime", lambda _: Runtime())
    monkeypatch.setattr(
        run_one,
        "evaluate",
        lambda *_: {
            "correct": False,
            "score": 0,
            "metadata": {
                "flashinfer": {
                    "category": "candidate_format_error",
                    "scorable": False,
                    "candidate_error": "fix signature",
                }
            },
        },
    )
    run_one.main()
    assert len(requests) == 4 and closed == [True]
    assert "fix signature" in requests[1].prompt
    if window is not None:
        assert requests[-1].metadata["history_rounds"] == (3,)
        assert "### 3-th attempt:" in requests[-1].prompt
        assert "### 1-th attempt:" not in requests[-1].prompt
        assert (tmp_path / "run/round-01/result.json").exists()
    elif reuse_session:
        assert "PUBLIC KERNEL CONTRACT" not in requests[1].prompt
    else:
        assert "PUBLIC KERNEL CONTRACT" in requests[1].prompt
        assert "def run(): return 1" in requests[1].prompt
