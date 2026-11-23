"""``sampling.thinking_token_budget``: a vLLM request field, opt-in, never sent to OpenAI."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from alphaapollo.reasoning.agents.external.agents.pi import SAMPLING_ENV, PiSession
from tests.unit.reasoning.runtime.test_external_pi import _NODE, _supports_transform_types

CONTRACT = Path(__file__).parent / "fixtures" / "pi_extension_thinking_budget_contract.mjs"


def test_the_budget_reaches_the_extension_only_when_configured():
    with_budget = PiSession(sampling={"temperature": 1, "thinking_token_budget": 1536})
    sent = json.loads(with_budget._settings.env[SAMPLING_ENV])
    assert sent == {"temperature": 1, "thinking_token_budget": 1536}
    plain = PiSession(sampling={"temperature": 1})
    assert "thinking_token_budget" not in json.loads(plain._settings.env[SAMPLING_ENV])
    assert PiSession()._settings.env is None or SAMPLING_ENV not in PiSession()._settings.env


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "1536", 2**53])
def test_the_budget_is_a_positive_integer(value):
    with pytest.raises(ValueError, match="thinking_token_budget"):
        PiSession(sampling={"thinking_token_budget": value})


@pytest.mark.parametrize("provider", ["openai", "openai-codex"])
def test_the_budget_is_refused_for_openai_providers(provider):
    with pytest.raises(ValueError, match="not sent to OpenAI's own API"):
        PiSession(provider=provider, sampling={"thinking_token_budget": 1536})


def test_the_extension_adds_the_budget_for_compatible_servers_only():
    if not _supports_transform_types():
        if os.environ.get("CI"):
            pytest.fail("CI must provide Node.js with TypeScript transform support")
        pytest.skip("a Node.js release with TypeScript transform support is required")
    completed = subprocess.run(
        [_NODE, "--experimental-transform-types", str(CONTRACT)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
