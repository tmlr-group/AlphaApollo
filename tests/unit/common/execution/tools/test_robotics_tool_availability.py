"""Tools and options whose modules a distribution omits fail at config time, by name."""

from __future__ import annotations

import pytest

from alphaapollo.domains.robotics.planning.methods._agentic import grants
from alphaapollo.domains.robotics.tools import catalog
from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.setup.robotics._methods import policies

_PERCEPTION = "alphaapollo.domains.robotics.tools.perception"


@pytest.fixture
def without_perception(monkeypatch):
    real = catalog.find_spec
    monkeypatch.setattr(
        catalog, "find_spec", lambda name: None if name == _PERCEPTION else real(name)
    )
    monkeypatch.delitem(catalog.__dict__, "SEGMENT_SPEC", raising=False)


def test_unavailable_tool_ids_names_only_omitted_modules(without_perception):
    assert catalog.unavailable_tool_ids(("control_arm", "segment", "move_to")) == ("segment",)


def test_grant_of_omitted_tool_is_rejected_by_name(without_perception):
    with pytest.raises(ValueError, match=r"\['segment'\] are not included"):
        grants.validate_evaluation_tool_ids(["segment", "finish"])


def test_spec_lookup_of_omitted_tool_raises_module_not_found(without_perception):
    with pytest.raises(ModuleNotFoundError, match="not included in this AlphaApollo distribution"):
        catalog.robotics_tool_spec("segment")


def test_vla_review_without_review_module_is_a_config_error(monkeypatch):
    monkeypatch.setattr(policies, "find_spec", lambda name: None)
    with pytest.raises(ConfigError, match="vla_review is not included"):
        policies._resolve_review_policy({"vla_review": True}, object(), ("control_arm", "vla_act"))
