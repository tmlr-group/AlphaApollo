"""An unavailable profiler must not be advertised as an executable Pi tool."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("fcntl", reason="FlashInfer requires Linux file locking")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples/software"))
from flashinfer_bench.pipeline import apollo_session, jev
from flashinfer_bench.workflow.jev import select_and_run

sys.path.pop(0)


@pytest.mark.parametrize("ncu_config", [None, "ncu.json"])
def test_runtime_capability_and_default_tools(tmp_path, monkeypatch, ncu_config):
    from alphaapollo.reasoning.agents.external.agents import pi

    monkeypatch.setattr(apollo_session, "verify", lambda _: ())
    monkeypatch.setattr(pi, "PiSession", lambda **kwargs: kwargs)
    runtime = apollo_session.make_runtime(
        dict(
            ncu_config=ncu_config,
            skills_directory="skills",
            audit_directory=tmp_path / "audit",
            pi_cli="pi",
            model="model",
            provider="provider",
            thinking="medium",
            max_turns=8,
            context_limit=16384,
            sampling={},
            workspace_root=tmp_path / "work",
        )
    )
    try:
        session = runtime._session_factory()
        assert {"read", "write", "edit", "bash"} <= set(session["tools"])
        assert ("ncu_profile" in session["tools"]) == (ncu_config is not None)
        assert ("ncu_report" in session["tools"]) == (ncu_config is not None)
        if ncu_config is None:
            assert session["mcp_servers"] == {}
        else:
            assert session["mcp_servers"]["flashinfer_ncu"]["args"][-1] == ncu_config
        assert session["isolate_discovery"] is True
    finally:
        runtime.close()


@pytest.mark.parametrize("value", [None, "", False, "missing"])
def test_public_entry_requires_explicit_unavailability(tmp_path, monkeypatch, value):
    task = tmp_path / "task.json"
    task.write_text(json.dumps(dict(task_id="gemm", problem="GEMM", metadata={"flashinfer": {}})))
    config = {
        key: str(tmp_path / key)
        for key in (
            "skills_directory",
            "audit_directory",
            "workspace_root",
            "queue_directory",
        )
    }
    config.update(run_id="run", pi_cli="pi", task_file=str(task), ncu_config=value)
    if value == "missing":
        del config["ncu_config"]
    calls = []
    monkeypatch.setattr(jev, "run_adaptive", lambda config, *args, **kw: calls.append(config))
    if value is None:
        select_and_run(config, tmp_path / "run", model="model", endpoint="unused", adaptive=True)
        assert calls[0]["ncu_config"] is None
    else:
        with pytest.raises(ValueError, match="ncu_config"):
            select_and_run(
                config, tmp_path / "run", model="model", endpoint="unused", adaptive=True
            )
        assert calls == []
