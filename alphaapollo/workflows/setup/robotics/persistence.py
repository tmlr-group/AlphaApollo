"""One evidence/cache layout shared by serial and task-process evaluation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from alphaapollo.domains.robotics.planning import EpisodeSpec, RoboticsRunManifest
from alphaapollo.domains.robotics.planning.manifests import robot_episode_fingerprint
from alphaapollo.domains.robotics.planning.profile import RobotEvaluationProfile
from alphaapollo.workflows.setup.robotics.records import (
    RoboticsRecord,
    load_run_record,
    robotics_episode_to_run_record,
    write_robot_episode_evidence,
    write_robotics_episode_plan,
    write_run_record,
)


@dataclass(frozen=True)
class EpisodePersistence:
    root: Path
    profile: RobotEvaluationProfile
    run_identity: str
    evaluator_identity: str
    formal_suites: tuple[str, ...]
    resume: bool = False

    def paths(self, spec: EpisodeSpec) -> tuple[str, Path, Path]:
        fingerprint = robot_episode_fingerprint(spec.to_dict())
        if fingerprint is None:
            raise RuntimeError("EpisodeSpec did not produce a stable JSON fingerprint")
        cache_key = hashlib.sha256(
            json.dumps(
                {"run_manifest_digest": self.run_identity, "episode_fingerprint": fingerprint},
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        episode_root = self.root / "episodes" / cache_key
        return fingerprint, episode_root / "result.json", episode_root / "episode.json"

    def load_cached(self, index: int, spec: EpisodeSpec) -> RoboticsRecord | None:
        if not self.resume:
            return None
        fingerprint, result_path, evidence_path = self.paths(spec)
        return load_run_record(
            result_path,
            problem_id=spec.episode_id,
            identity_digest=self.run_identity,
            fingerprint=fingerprint,
            evaluator_identity=self.evaluator_identity,
            expected_trajectory_location=evidence_path,
            expected_problem_index=index,
            expected_suite_task_count=self.profile.suite(spec.suite).task_count,
            expected_rollouts_per_task=self.profile.rollouts_per_task,
            expected_formal_suites=self.formal_suites,
        )

    def persist(
        self,
        index: int,
        spec: EpisodeSpec,
        result: object,
        elapsed_seconds: Callable[[], float],
    ) -> RoboticsRecord:
        fingerprint, result_path, evidence_path = self.paths(spec)
        evidence_digest = write_robot_episode_evidence(
            evidence_path, result, evaluator_identity=self.evaluator_identity
        )
        record = robotics_episode_to_run_record(
            result,
            problem_index=index,
            suite_task_count=self.profile.suite(spec.suite).task_count,
            rollouts_per_task=self.profile.rollouts_per_task,
            formal_suites=self.formal_suites,
            evidence_digest=evidence_digest,
            trajectory_location=evidence_path,
            wall_seconds=elapsed_seconds(),
        )
        write_run_record(
            result_path,
            record,
            identity_digest=self.run_identity,
            fingerprint=fingerprint,
            evaluator_identity=self.evaluator_identity,
            error=getattr(result, "error", None),
        )
        return record

    def write_plan(self, episodes: Sequence[EpisodeSpec], manifest: RoboticsRunManifest) -> None:
        entries = []
        for index, spec in enumerate(episodes):
            fingerprint, result_path, evidence_path = self.paths(spec)
            entries.append(
                {
                    "index": index,
                    "episode": spec.to_dict(),
                    "fingerprint": fingerprint,
                    "result": result_path.relative_to(self.root).as_posix(),
                    "evidence": evidence_path.relative_to(self.root).as_posix(),
                    "suite_task_count": self.profile.suite(spec.suite).task_count,
                    "rollouts_per_task": self.profile.rollouts_per_task,
                    "formal_suites": list(self.formal_suites),
                }
            )
        write_robotics_episode_plan(self.root, entries, manifest)
