"""FlashInfer runtime options reach the native Pi session without changing its defaults."""

from pathlib import Path

import pytest
from flashinfer_bench.agents import apollo_session


@pytest.mark.parametrize("timeout", [None, 120])
def test_tokenize_timeout_preserves_native_option(tmp_path, monkeypatch, timeout):
    from alphaapollo.reasoning.agents import external_agent_runtime
    from alphaapollo.reasoning.agents.external.agents import pi

    observed = {}
    monkeypatch.setattr(apollo_session, "verify", lambda _: [Path("/skill")])
    monkeypatch.setattr(pi, "PiSession", lambda **kw: observed.update(kw))
    monkeypatch.setattr(
        external_agent_runtime, "ExternalAgentRuntime", lambda factory, **kw: factory()
    )
    config = dict(
        skills_directory="/skill",
        audit_directory=str(tmp_path / "audit"),
        pi_cli="pi",
        model="model",
        provider="provider",
        thinking="medium",
        max_turns=128,
        context_limit=131072,
        sampling={"seed": 0},
        workspace_root=str(tmp_path / "workspace"),
        ncu_config="/ncu.json",
    )
    if timeout is not None:
        config["tokenize_timeout_s"] = timeout
    apollo_session.make_runtime(config)
    assert observed["tokenize_timeout_s"] == timeout
    assert observed["timeout_s"] is None
    assert observed["max_turns"] == 128
    assert observed["sampling"] == {"seed": 0}
