"""OpenAI transport keeps the native finite-menu admission and failure semantics."""

import io
import json
from pathlib import Path

import pytest

from alphaapollo.workflows import decisions
from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.decision_transport import openai_request, openai_response


@pytest.fixture
def menu():
    return {
        "model": "decision-model",
        "state": {"public_problem": "Public task"},
        "questions": {
            "next_bound": {
                "type": "choice",
                "instructions": "Next action?",
                "criteria": {"continue": "Revise", "stop": "Finish"},
            }
        },
    }


def response(menu, *, content=None):
    return {
        "model": menu["model"],
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps({"next_bound": "continue"})
                    if content is None
                    else content,
                },
            }
        ],
        "usage": {"completion_tokens": 12},
    }


def test_schema_and_normalization(menu):
    wire = openai_request(menu)
    schema = wire["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["next_bound"]["enum"] == ["continue", "stop"]
    assert schema["required"] == ["next_bound"] and not schema["additionalProperties"]
    assert wire["max_tokens"] == 1024 and wire["temperature"] == 0
    assert wire["chat_template_kwargs"] == {"enable_thinking": False}
    normalized = openai_response(menu, response(menu))
    assert normalized["answers"] == {"next_bound": {"type": "choice", "choice": "continue"}}
    assert normalized["usage"] == {"completion_tokens": 12}


@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        "not json",
        "[]",
        "{}",
        '{"wrong":"continue"}',
        '{"next_bound":"escape"}',
        '{"next_bound":null}',
        '{"next_bound":[]}',
    ],
)
def test_rejects_invalid_content(menu, content):
    raw = response(menu)
    raw["choices"][0]["message"]["content"] = content
    with pytest.raises(ConfigError):
        openai_response(menu, raw)


@pytest.mark.parametrize("change", ["length", "wrong_model", "two", "empty", "not_object"])
def test_rejects_invalid_envelope(menu, change):
    raw = response(menu)
    if change == "length":
        raw["choices"][0]["finish_reason"] = "length"
    elif change == "wrong_model":
        raw["model"] = "foreign-model"
    elif change == "two":
        raw["choices"] *= 2
    elif change == "empty":
        raw["choices"] = []
    else:
        raw = []
    with pytest.raises(ConfigError):
        openai_response(menu, raw)


def test_real_bridge_via_openai_preserves_wire_and_native_evidence(tmp_path, monkeypatch):
    example = (
        Path(__file__).resolve().parents[3] / "tests/fixtures/workflow_decisions/manifest.json"
    )
    manifest = json.loads(example.read_text())
    manifest["host"]["defaults"] = ["_self_"]
    source = tmp_path / "manifest.json"
    source.write_text(json.dumps(manifest))
    calls = []

    def send(req, timeout):
        wire = json.loads(req.data)
        calls.append(wire)
        assert req.get_header("Authorization") == "Bearer secret"
        properties = wire["response_format"]["json_schema"]["schema"]["properties"]
        answer = {k: v["enum"][0] for k, v in properties.items()}
        return io.BytesIO(
            json.dumps(
                {
                    "model": wire["model"],
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": json.dumps(answer)}}
                    ],
                    "usage": {"completion_tokens": 9},
                }
            ).encode()
        )

    monkeypatch.setattr(decisions, "urlopen", send)
    output = tmp_path / "evidence"
    decisions.decide(
        source,
        {"problem": "Public task"},
        output,
        endpoint="http://host/v1/chat/completions",
        protocol="openai",
        api_key="secret",
    )
    assert calls
    assert json.loads((output / "status.json").read_text())["protocol"] == "openai"
    assert len(list(output.glob("wire-request-*.json"))) == len(calls)
    assert len(list(output.glob("normalized-response-*.json"))) == len(calls)
    assert all(
        c["usage"]["completion_tokens"] == 9
        for c in json.loads((output / "calls.json").read_text())
    )
    assert "secret" not in "".join(p.read_text() for p in output.glob("*.json"))
