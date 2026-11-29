"""The comparison uses the real Runtime and keeps cleanup and grading private."""

from __future__ import annotations

import json

import pytest

from alphaapollo.reasoning.agents.external import smoke
from alphaapollo.reasoning.agents.external_agent_runtime import ExternalEvent, ExternalRunOutcome


@pytest.mark.parametrize("fails", [False, True])
def test_comparison_closes_real_runtime_and_records_only_observed_result(
    tmp_path, monkeypatch, fails
):
    sessions = []
    captured = []

    class Session:
        closed = False

        def run(self, task, *, workspace):
            captured.append((task, workspace))
            assert smoke.EXPECTED_ANSWER not in task.prompt
            assert smoke.EXPECTED_ANSWER not in task.system
            assert workspace.is_dir()
            if fails:
                raise RuntimeError("observed session failure")
            return ExternalRunOutcome(
                final_text="Final answer: 204",
                events=(ExternalEvent(kind="message", content="Final answer: 204"),),
            )

        def close(self):
            self.closed = True

    def factory(name, options):
        assert name == "codex"
        assert options["timeout_s"] == 17

        def create():
            session = Session()
            sessions.append(session)
            return session

        return create

    monkeypatch.setattr(smoke, "which", lambda binary: "/test/bin/" + binary)
    monkeypatch.setattr(smoke, "session_factory", factory)
    messages = []
    rows = smoke.run_comparison(["codex"], timeout_s=17, out=tmp_path, progress=messages.append)
    assert len(sessions) == 1
    assert sessions[0].closed
    assert not captured[0][1].exists()
    assert rows[0]["status"] == ("error" if fails else "ok")
    if fails:
        assert "observed session failure" in rows[0]["detail"]
        assert not (tmp_path / "codex.json").exists()
    else:
        assert rows[0]["correct"] is True
        assert rows[0]["trainable"] is False
        saved = json.loads((tmp_path / "codex.json").read_text())
        assert saved["final_text"] == "Final answer: 204"
        assert saved["turns"][0]["text"] == "Final answer: 204"
    assert messages[0] == "[codex] running (timeout 17s) ..."


def test_unknown_agent_is_rejected_before_any_runtime_is_created(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("unknown agent created a runtime")

    monkeypatch.setattr(smoke, "session_factory", unexpected)
    with pytest.raises(smoke.UnknownAgentError, match="unknown agents"):
        smoke.run_comparison(["codex", "unknown"])


def test_missing_cli_is_an_observed_failure_without_a_runtime(monkeypatch):
    monkeypatch.setattr(smoke, "which", lambda binary: None)
    assert smoke.run_comparison(["codex"]) == [{"agent": "codex", "status": "missing_cli"}]


def test_core_cli_preserves_failure_and_unknown_exit_codes(monkeypatch, capsys):
    from alphacore_cli.external_smoke import main

    monkeypatch.setattr(smoke, "which", lambda binary: None)
    assert main(["--agents", "codex"]) == 1
    assert "missing_cli" in capsys.readouterr().out
    assert main(["--agents", "unknown"]) == 2
    assert "unknown agents" in capsys.readouterr().err
