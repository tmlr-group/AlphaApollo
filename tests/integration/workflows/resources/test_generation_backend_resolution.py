"""Generation backends build from the effective options resolved by validation."""

from types import SimpleNamespace

from alphaapollo.workflows.setup.resources import runtime as runtime_resources


def test_codex_subscription_defaults_are_resolved_before_construction(monkeypatch) -> None:
    constructed: list[dict[str, object]] = []

    class Backend:
        capabilities = SimpleNamespace(token_native=False)

        def __init__(self, **options: object) -> None:
            constructed.append(options)

    monkeypatch.setattr(
        "alphaapollo.reasoning.agents.model.CodexSubscriptionGenerationBackend",
        Backend,
    )
    spec = runtime_resources._validate_backend_options(
        {"type": "codex_subscription"},
        where="generation backend",
    )

    backend = runtime_resources._build_backend(spec, verifier_formats={})

    assert constructed == [
        {
            "timeout_s": 1200.0,
            "max_retries": 0,
            "max_concurrency": 1,
            "reasoning_effort": "medium",
        }
    ]
    backend.close()
