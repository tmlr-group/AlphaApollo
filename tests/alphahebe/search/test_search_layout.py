"""Ownership guards for specialized artifact-search namespaces."""

from pathlib import Path

import alphahebe
from alphahebe.search.prompt.sampling import MessageLLM as PromptMessageLLM
from alphahebe.search.sampling import MessageLLM


def test_future_artifact_search_namespaces_state_their_entry_conditions() -> None:
    root = Path(alphahebe.__file__).parent
    placeholders = (
        root / "artifacts" / "tool" / "README.md",
        root / "search" / "workflow" / "README.md",
        root / "search" / "tool" / "README.md",
    )

    for readme in placeholders:
        text = readme.read_text(encoding="utf-8")
        assert "Add Python" in text
        assert list(readme.parent.glob("*.py")) == []


def test_prompt_sampling_reexports_the_shared_message_contract() -> None:
    assert PromptMessageLLM is MessageLLM
