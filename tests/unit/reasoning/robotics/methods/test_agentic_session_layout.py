"""Compatibility and layout tests for the split agentic session facade."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

from alphaapollo.domains.robotics.planning.methods import agentic
from alphaapollo.domains.robotics.planning.methods._agentic import session as session_facade
from alphaapollo.domains.robotics.planning.methods._agentic._session import (
    environment,
    episode,
    memory,
    services,
    session,
    specs,
    workspace,
)

_FACADE = Path(session_facade.__file__)


def test_agentic_session_facade_contains_only_reexports() -> None:
    tree = ast.parse(_FACADE.read_text(encoding="utf-8"))
    other: list[str] = []
    exported: list[str] = []
    imported: list[str] = []
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.ImportFrom):
            imported.extend(alias.asname or alias.name for alias in node.names)
            continue
        if index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, ast.Assign) and [
            target.id for target in node.targets if isinstance(target, ast.Name)
        ] == ["__all__"]:
            exported = [element.value for element in node.value.elts]  # type: ignore[attr-defined]
            continue
        other.append(f"{type(node).__name__} at line {node.lineno}")
    assert other == []
    assert exported
    assert sorted(exported) == sorted(imported)


def test_agentic_session_facade_reexports_split_implementations() -> None:
    assert session_facade.AgentEpisode is episode.AgentEpisode
    assert session_facade.AgentEpisodeSession is session.AgentEpisodeSession
    assert session_facade.EpisodeMemory is memory.EpisodeMemory
    assert session_facade._episode_task_key is memory._episode_task_key
    assert session_facade._DetachedPerceptionProvider is services._DetachedPerceptionProvider
    assert agentic.AgentEpisodeSession is session.AgentEpisodeSession
    assert agentic.EpisodeMemory is memory.EpisodeMemory


def test_private_session_modules_do_not_import_facade() -> None:
    for module in (memory, services, specs, workspace, environment, session, episode):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "_agentic.session" not in source
        assert "from .. import session" not in source


def test_agent_episode_compatibility_hooks_accept_lightweight_namespaces() -> None:
    stub_session = SimpleNamespace(
        _locate_service=None,
        _locate_service_identity=None,
        _workspace=None,
    )
    stub_episode = SimpleNamespace(_session=stub_session, _toolset=None)

    assert session_facade.AgentEpisode._check_locate_service(stub_episode) is None
    assert session_facade.AgentEpisode._locate_service_evidence(stub_episode) == {}
    assert session_facade.AgentEpisode._episode_workspace(stub_episode) == {}
