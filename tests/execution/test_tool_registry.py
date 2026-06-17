"""Unit tests for the ToolRegistry YAML + ToolSpec facade over ToolGroup (02-03, EXEC-02).

The ToolRegistry is a thin declarative surface over the house ``core/tools``
``ToolGroup`` decorator registry: a frozen ``ToolSpec`` is the registration unit,
and ``configs/tools.yaml`` binds each ``ToolSpec.id`` to an existing ``ToolGroup``
tool name. These tests are GPU/Docker/network-free — they wrap a lightweight
in-process ``ToolGroup`` built with the public ``@tool`` decorator (the framework's
own idiom), so no heavy tool collaborators are imported.

Enumerated assertions:

(a) a registered ToolSpec is retrievable by id and ``get`` returns the live
    ToolGroup callable, which actually executes.
(b) ``list_`` returns every registered ToolSpec.
(c) an unknown id raises a clear ``ToolRegistryError``.
(d) registering a ToolSpec bound to a non-existent ToolGroup tool fails loud.
(e) ``load_yaml`` over a real config maps at least one ToolSpec.id -> a ToolGroup
    tool name, and skips bindings whose tool is not present (the lean4 placeholder).
(f) the shipped ``configs/tools.yaml`` parses and registers ``python`` -> the
    ``python_code`` ToolGroup tool.
(g) loading a ToolSpec with an unknown field is rejected by the frozen contract
    (extra="forbid" — the registry does not widen ToolSpec).
(h) malformed YAML entries fail loud with ``ToolRegistryError``.
"""

from __future__ import annotations

import pathlib

import pydantic
import pytest
import yaml

from alphaapollo.core.tools.core import ToolGroup, tool
from alphaapollo.execution import ToolRegistry, ToolRegistryError
from alphaapollo.schema.models import ToolSpec


# ---------------------------------------------------------------------------
# Lightweight in-process ToolGroup (the house @tool decorator idiom) — no heavy
# collaborators, so the suite stays GPU/Docker/network-free.
# ---------------------------------------------------------------------------
class _FakeToolGroup(ToolGroup):
    """A minimal ToolGroup exposing one real ``@tool`` method named ``python_code``."""

    def __init__(self) -> None:
        super().__init__(name="FakeToolGroup")

    @tool
    def python_code(self, code: str) -> dict:
        """Echo tool standing in for the real Python executor."""
        return {"ran": code, "score": 1}


@pytest.fixture
def fake_group() -> _FakeToolGroup:
    return _FakeToolGroup()


# (a) register -> get returns a working callable
def test_register_and_get_returns_callable(fake_group: _FakeToolGroup) -> None:
    registry = ToolRegistry(fake_group)
    spec = ToolSpec(id="python", trust_level=2)
    registry.register(spec, tool_name="python_code")

    got_spec, func = registry.get("python")
    assert got_spec is spec
    assert callable(func)
    assert func(code="print(1)") == {"ran": "print(1)", "score": 1}


# (b) list_ returns the registered spec
def test_list_returns_registered_specs(fake_group: _FakeToolGroup) -> None:
    registry = ToolRegistry(fake_group)
    spec = ToolSpec(id="python")
    registry.register(spec, tool_name="python_code")
    assert registry.list_() == [spec]


# (c) unknown id raises a clear error
def test_get_unknown_id_raises(fake_group: _FakeToolGroup) -> None:
    registry = ToolRegistry(fake_group)
    with pytest.raises(ToolRegistryError):
        registry.get("does-not-exist")


# (d) binding to a non-existent ToolGroup tool fails loud
def test_register_dangling_tool_name_raises(fake_group: _FakeToolGroup) -> None:
    registry = ToolRegistry(fake_group)
    with pytest.raises(ToolRegistryError):
        registry.register(ToolSpec(id="ghost"), tool_name="no_such_tool")


# (e) load_yaml maps id -> tool name and skips not-yet-present bindings
def test_load_yaml_maps_and_skips(fake_group: _FakeToolGroup, tmp_path: pathlib.Path) -> None:
    cfg = tmp_path / "tools.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "alphaapollo": {
                    "tools": [
                        {"id": "python", "tool_name": "python_code", "trust_level": 2},
                        # lean4 is not in the fake group -> must be skipped, not error.
                        {"id": "lean4", "tool_name": "lean4", "trust_level": 3},
                    ]
                }
            }
        )
    )
    registry = ToolRegistry.from_yaml(fake_group, cfg)
    ids = [s.id for s in registry.list_()]
    assert "python" in ids
    assert "lean4" not in ids  # skipped: bound tool absent from the ToolGroup


# (f) the shipped configs/tools.yaml parses + registers python -> python_code
def test_shipped_config_registers_python(fake_group: _FakeToolGroup) -> None:
    shipped = (
        pathlib.Path(__file__).resolve().parents[2]
        / "alphaapollo"
        / "execution"
        / "configs"
        / "tools.yaml"
    )
    assert shipped.exists()
    registry = ToolRegistry.from_yaml(fake_group, shipped)
    spec, func = registry.get("python")
    assert spec.id == "python"
    assert callable(func)


# (g) frozen ToolSpec rejects unknown fields (registry does not widen the contract)
def test_yaml_unknown_field_rejected(fake_group: _FakeToolGroup, tmp_path: pathlib.Path) -> None:
    cfg = tmp_path / "bad.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {"alphaapollo": {"tools": [{"id": "python", "tool_name": "python_code", "bogus": 1}]}}
        )
    )
    registry = ToolRegistry(fake_group)
    # #29-D1: narrowed from the broad pytest.raises(Exception) — the rejection
    # must come specifically from ToolSpec's extra="forbid", not any error.
    with pytest.raises(pydantic.ValidationError):
        registry.load_yaml(cfg)


# ---------------------------------------------------------------------------
# #29-C: untested load_yaml fail-loud branches
# ---------------------------------------------------------------------------
def test_load_yaml_unreadable_config_raises(fake_group: _FakeToolGroup, tmp_path: pathlib.Path) -> None:
    """A missing/unreadable config path raises ToolRegistryError (#29-C, OSError branch)."""
    registry = ToolRegistry(fake_group)
    with pytest.raises(ToolRegistryError):
        registry.load_yaml(tmp_path / "does-not-exist.yaml")


def test_load_yaml_empty_config_raises(fake_group: _FakeToolGroup, tmp_path: pathlib.Path) -> None:
    """An empty YAML file raises ToolRegistryError (#29-C)."""
    cfg = tmp_path / "empty.yaml"
    cfg.write_text("")
    with pytest.raises(ToolRegistryError):
        ToolRegistry(fake_group).load_yaml(cfg)


def test_load_yaml_missing_namespace_raises(fake_group: _FakeToolGroup, tmp_path: pathlib.Path) -> None:
    """A config without the 'alphaapollo.tools' namespace raises ToolRegistryError (#29-C)."""
    cfg = tmp_path / "no_ns.yaml"
    cfg.write_text(yaml.safe_dump({"something_else": {"tools": []}}))
    with pytest.raises(ToolRegistryError):
        ToolRegistry(fake_group).load_yaml(cfg)


def test_load_yaml_tools_not_a_list_raises(fake_group: _FakeToolGroup, tmp_path: pathlib.Path) -> None:
    """'alphaapollo.tools' that is not a list raises ToolRegistryError (#29-C)."""
    cfg = tmp_path / "bad_tools.yaml"
    cfg.write_text(yaml.safe_dump({"alphaapollo": {"tools": {"id": "python"}}}))
    with pytest.raises(ToolRegistryError):
        ToolRegistry(fake_group).load_yaml(cfg)


# (h) malformed YAML entries fail loud with ToolRegistryError
def test_yaml_entry_must_be_mapping(fake_group: _FakeToolGroup, tmp_path: pathlib.Path) -> None:
    cfg = tmp_path / "bad_entry.yaml"
    cfg.write_text(yaml.safe_dump({"alphaapollo": {"tools": ["not-a-dict"]}}))
    registry = ToolRegistry(fake_group)
    with pytest.raises(ToolRegistryError):
        registry.load_yaml(cfg)


@pytest.mark.parametrize(
    "entry",
    [
        {"tool_name": "python_code"},
        {"id": 123, "tool_name": "python_code"},
    ],
)
def test_yaml_entry_requires_string_id(
    fake_group: _FakeToolGroup,
    tmp_path: pathlib.Path,
    entry: dict,
) -> None:
    cfg = tmp_path / "bad_id.yaml"
    cfg.write_text(yaml.safe_dump({"alphaapollo": {"tools": [entry]}}))
    registry = ToolRegistry(fake_group)
    with pytest.raises(ToolRegistryError):
        registry.load_yaml(cfg)


def test_yaml_tool_name_must_be_string(
    fake_group: _FakeToolGroup,
    tmp_path: pathlib.Path,
) -> None:
    cfg = tmp_path / "bad_tool_name.yaml"
    cfg.write_text(
        yaml.safe_dump({"alphaapollo": {"tools": [{"id": "python", "tool_name": 123}]}})
    )
    registry = ToolRegistry(fake_group)
    with pytest.raises(ToolRegistryError):
        registry.load_yaml(cfg)


def test_yaml_duplicate_ids_rejected(
    fake_group: _FakeToolGroup,
    tmp_path: pathlib.Path,
) -> None:
    cfg = tmp_path / "duplicate_ids.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "alphaapollo": {
                    "tools": [
                        {"id": "python", "tool_name": "python_code"},
                        {"id": "python", "tool_name": "python_code"},
                    ]
                }
            }
        )
    )
    registry = ToolRegistry(fake_group)
    with pytest.raises(ToolRegistryError):
        registry.load_yaml(cfg)


if __name__ == "__main__":  # pragma: no cover — direct-run convenience
    import sys

    sys.exit(pytest.main([__file__, "-x", "-q"]))
