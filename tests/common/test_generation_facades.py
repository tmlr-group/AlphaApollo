from __future__ import annotations

from types import SimpleNamespace

from alphaapollo.core.generation.api_generation import APIAgent


class _Completions:
    def __init__(self) -> None:
        self.last_kwargs: dict | None = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        message = SimpleNamespace(
            content="  final answer  ", reasoning_content="  hidden work  "
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class _Client:
    def __init__(self) -> None:
        self.completions = _Completions()
        self.chat = SimpleNamespace(completions=self.completions)


def test_api_agent_preserves_observation_facade_and_reasoning_format(monkeypatch) -> None:
    client = _Client()
    monkeypatch.setattr("openai.OpenAI", lambda **_: client)
    agent = APIAgent(
        base_url="http://localhost:8000/v1",
        api_key="not-logged",
        model_name="model-a",
        temperature=0.4,
        max_tokens=321,
        system_prompt="system",
    )

    assert agent.get_action("observation") == (
        "<think>\nhidden work\n</think>\nfinal answer"
    )
    assert client.completions.last_kwargs == {
        "model": "model-a",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "observation"},
        ],
        "temperature": 0.4,
        "max_tokens": 321,
        "n": 1,
    }
    assert agent.client is client
