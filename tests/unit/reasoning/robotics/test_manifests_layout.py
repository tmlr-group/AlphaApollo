"""Compatibility and layout tests for the split planning.manifests facade."""

from __future__ import annotations

import ast
from pathlib import Path

from alphaapollo.domains.robotics import planning
from alphaapollo.domains.robotics.planning import manifests
from alphaapollo.domains.robotics.planning._manifests import (
    identity,
    ledgers,
    models,
    payload,
    schema,
    stop_semantics,
    validation,
)

_FACADE = Path(manifests.__file__)
_PRIVATE_MODULES = (schema, identity, models, payload, ledgers, stop_semantics, validation)


def test_manifests_facade_contains_only_reexports() -> None:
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


def test_manifests_facade_reexports_split_implementations() -> None:
    assert (
        manifests.ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION
        is schema.ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION
    )
    assert (
        manifests.ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION
        is schema.ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION
    )
    assert manifests.RoboticsRunManifest is identity.RoboticsRunManifest
    assert manifests.validate_location_free_identity is identity.validate_location_free_identity
    assert manifests.robot_episode_fingerprint is identity.robot_episode_fingerprint
    assert manifests.robot_episode_plan_digest is identity.robot_episode_plan_digest
    assert manifests.EvaluationEvidence is models.EvaluationEvidence
    assert manifests.EpisodeProjection is models.EpisodeProjection
    assert manifests.EpisodeEvidenceRejection is models.EpisodeEvidenceRejection
    assert manifests.build_episode_evidence_payload is payload.build_episode_evidence_payload
    assert manifests.project_episode_result is payload.project_episode_result
    assert manifests.validate_episode_evidence is validation.validate_episode_evidence
    assert manifests.project_episode_evidence is validation.project_episode_evidence
    assert manifests.validate_episode_projection is validation.validate_episode_projection

    for name in (
        "EpisodeProjection",
        "EvaluationEvidence",
        "RoboticsRunManifest",
        "build_episode_evidence_payload",
        "project_episode_evidence",
        "project_episode_result",
        "robot_episode_fingerprint",
        "validate_episode_projection",
        "validate_location_free_identity",
    ):
        assert getattr(planning, name) is getattr(manifests, name), name


def test_private_manifest_modules_do_not_import_facade() -> None:
    for module in _PRIVATE_MODULES:
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != manifests.__name__
            elif isinstance(node, ast.ImportFrom):
                assert node.module != manifests.__name__
                if node.module == planning.__name__:
                    assert all(alias.name != "manifests" for alias in node.names)


def test_rejection_logger_preserves_public_facade_name() -> None:
    assert validation.logger.name == manifests.__name__
