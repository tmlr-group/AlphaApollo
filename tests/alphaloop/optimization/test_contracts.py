from __future__ import annotations

import pytest

from alphaloop.optimization import (
    PromptPatch,
    ReasoningModuleVersion,
    RolePromptTarget,
    text_digest,
)


def test_prompt_patch_is_a_text_only_role_mutation() -> None:
    patch = PromptPatch(
        target=RolePromptTarget("solver"),
        before_digest=text_digest("seed"),
        after_text="better",
        operator="gepa",
    )

    assert patch.target.role_id == "solver"
    assert patch.before_digest == text_digest("seed")
    assert patch.after_text == "better"


def test_reasoning_module_version_records_parent_lineage() -> None:
    version = ReasoningModuleVersion("v2", "v1", "artifact://v2", "digest-v2")

    assert version.parent_version_id == "v1"


def test_reasoning_module_version_cannot_parent_itself() -> None:
    with pytest.raises(ValueError, match="own parent"):
        ReasoningModuleVersion("v1", "v1", "artifact://v1", "digest-v1")
