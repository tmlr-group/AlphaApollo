"""Contract tests for ALE-Bench's canonical Verifier entry point."""

from types import SimpleNamespace

import pytest

from examples.math.ale_bench import unified_verifier


def test_unified_verifier_defaults_to_official_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, object]]] = []
    expected = SimpleNamespace(kind="official")
    monkeypatch.setattr(
        unified_verifier,
        "create_official_verifier",
        lambda config: calls.append(("official", config)) or expected,
    )

    assert unified_verifier.create_verifier({"source_revision": "revision"}) is expected
    assert calls == [("official", {"source_revision": "revision"})]


def test_unified_verifier_routes_iterative_without_leaking_discriminator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []
    expected = SimpleNamespace(kind="iterative")
    monkeypatch.setattr(
        unified_verifier,
        "create_feedback_verifier",
        lambda config: calls.append(("iterative", config)) or expected,
    )

    assert (
        unified_verifier.create_verifier(
            {"mode": "iterative", "source_revision": "revision", "round_budget": 4}
        )
        is expected
    )
    assert calls == [("iterative", {"source_revision": "revision", "round_budget": 4})]


@pytest.mark.parametrize("mode", [None, 1, True])
def test_unified_verifier_rejects_non_string_mode(mode: object) -> None:
    with pytest.raises(TypeError, match="mode must be a string"):
        unified_verifier.create_verifier({"mode": mode})


def test_unified_verifier_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="must be one of"):
        unified_verifier.create_verifier({"mode": "private"})
