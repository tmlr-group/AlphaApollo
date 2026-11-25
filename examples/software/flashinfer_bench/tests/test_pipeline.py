"""Shared loop identity and failure-boundary contracts."""

import json
from pathlib import Path

import pytest
from flashinfer_bench.pipeline import AgentAdapter, run_chain
from flashinfer_bench.run import execute, read_config


class Fake(AgentAdapter):
    resume = True

    def __init__(self):
        self.config = {"rounds": 2}
        self.task = {"task_id": "fixture"}
        self.generated = 0
        self.scored = 0
        self.accepted = []
        self.closed = False

    def start(self, root):
        pass

    def prepare(self, number, folder):
        return number

    def generate(self, request, folder):
        self.generated += 1
        return f"# round {request}\n", {}

    def evaluate(self, source, folder, generation):
        self.scored += 1
        return {"valid": True}

    def record(self, source, generation, result, folder):
        return result

    def accept(self, number, source, record):
        self.accepted.append((number, source))

    def finish(self, root, records):
        return records

    def close(self):
        self.closed = True


def test_resume_replays_feedback_without_regeneration(tmp_path):
    first = Fake()
    records = run_chain(first, tmp_path / "run")
    assert first.generated == first.scored == 2 and first.closed
    second = Fake()
    assert run_chain(second, tmp_path / "run") == records
    assert second.generated == second.scored == 0
    assert second.accepted == first.accepted
    assert second.closed


def test_changed_candidate_rejected_before_new_round(tmp_path):
    root = tmp_path / "run"
    run_chain(Fake(), root)
    candidate = root / "round-01/candidate.py"
    candidate.write_text("tampered")
    adapter = Fake()
    with pytest.raises(ValueError, match="History source"):
        run_chain(adapter, root)
    assert not adapter.generated and not adapter.scored and adapter.closed
    assert candidate.read_text() == "tampered"


def test_scoring_failure_keeps_candidate_and_closes(tmp_path):
    adapter = Fake()

    def fail(*args):
        raise RuntimeError("scorer unavailable")

    adapter.evaluate = fail
    root = tmp_path / "run"
    with pytest.raises(RuntimeError, match="scorer unavailable"):
        run_chain(adapter, root)
    assert (root / "round-01/candidate.py").read_text() == "# round 1\n"
    assert not (root / "round-01/result.json").exists()
    assert not (root / "round-02").exists()
    assert adapter.closed
    assert json.loads((root / "status.json").read_text())["completed"] == 0


def test_templates_select_three_native_adapters():
    root = Path(__file__).resolve().parents[1]
    for agent in ("direct", "pi", "apollo"):
        config = read_config(root / "configs" / (agent + ".yaml"))
        assert config["agent"] == agent
        assert config["settings"]["rounds"] == 10


def test_invalid_round_count_before_output_creation(tmp_path):
    with pytest.raises(ValueError, match="positive integer"):
        execute({"agent": "pi", "settings": {"rounds": 0}}, {}, tmp_path / "run")
    assert not (tmp_path / "run").exists()
