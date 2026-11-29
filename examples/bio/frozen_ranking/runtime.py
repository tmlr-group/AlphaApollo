"""Run Pi on bounded evidence receipts and seal every complete ranking."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np

from alphaapollo.prompts import prompt_resource

from .config import FrozenRankingConfig, sha256

if TYPE_CHECKING:
    from examples.bio.pi_profile import PiProfile

    from .evidence import SplitEvidence

METHOD = "pi_apollo"
LEGACY_METHOD = "pi_qwen_apollo"
PROMPT = prompt_resource("domains.bio.frozen_ranking.system", suffix=".txt").read_text(
    encoding="utf-8"
)


def write_json(path: Path, value) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as stream:
        json.dump(value, stream, allow_nan=False, ensure_ascii=True)
        stream.write("\n")
        stream.flush()
        os.link(stream.name, path)


def task_id(split: str, hallmark: str) -> str:
    return f"k562-{split}-{hallmark}"


def run_episode(
    config: FrozenRankingConfig,
    output: Path,
    evidence: SplitEvidence,
    column: int,
    audit: Path | None,
    profile: PiProfile,
    environment: Mapping[str, str],
) -> np.ndarray:
    from alphaapollo.reasoning.agents import AgentTask
    from examples.bio.agent import build_bio_external_agent_runtime

    runtime_config = config.runtime
    hallmark = evidence.hallmarks[column]
    identity = task_id(evidence.split, hallmark)
    episode = output / "episodes" / identity
    episode.mkdir(mode=0o700)
    sources = {}
    for source, matrix in (("state", evidence.state), ("database", evidence.database)):
        if matrix is None:
            continue
        path = episode / f"{source}-evidence.json"
        vector = matrix[:, column]
        write_json(path, {"scores": dict(zip(evidence.ids, vector.tolist(), strict=True))})
        sources[source] = {
            "source": source,
            "covered": int((vector > 0).sum()),
            "candidate_count": len(evidence.ids),
            "workspace_file": path.name,
            "sha256": sha256(path),
        }
    bridge_config = episode / "tool-config.json"
    write_json(
        bridge_config, {"sources": sources, "max_tool_attempts": runtime_config.max_tool_attempts}
    )
    runtime = build_bio_external_agent_runtime(
        agent="pi",
        model=runtime_config.model,
        bridge={
            "command": sys.executable,
            "args": ["-m", "examples.bio.frozen_ranking.tool_server", str(bridge_config)],
        },
        session_options={
            "provider": profile.provider,
            "thinking": runtime_config.reasoning_effort,
            "timeout_s": runtime_config.timeout_s,
            "audit_directory": audit,
            "compaction": profile.settings["compaction"],
            "env": environment,
        },
        workspace_root=episode / "agent-workspace",
    )
    try:
        report = runtime.run(
            AgentTask(
                task_id=identity,
                system=PROMPT,
                prompt=json.dumps(
                    {
                        "split": evidence.split,
                        "hallmark": hallmark,
                        "candidate_count": len(evidence.ids),
                        "queries": [f"query_{source}" for source in sources],
                    }
                ),
            )
        )
    finally:
        runtime.close()

    observed = report.metadata["external"]
    if (
        observed.get("identity_consistent") is not True
        or observed.get("provider") != profile.provider
        or observed.get("model") != profile.model_id
    ):
        raise RuntimeError(
            f"{identity} did not report a consistent Pi identity matching {runtime_config.model}"
        )

    receipt_path = episode / "tool-receipts.jsonl"
    calls = (
        [json.loads(line) for line in receipt_path.read_text().splitlines()]
        if receipt_path.is_file()
        else []
    )
    actions = [call["action"] for call in calls]
    if (
        report.termination_reason != "final"
        or len(actions) != len(sources) + 1
        or actions[-1] != "finalize"
        or sorted(actions[:-1]) != sorted(f"query_{source}" for source in sources)
    ):
        raise RuntimeError(
            f"{identity} ended without valid Apollo finalization ({report.termination_reason})"
        )
    scores = evidence.ranking(column)
    write_json(episode / "ranking.json", dict(zip(evidence.ids, scores.tolist(), strict=True)))
    return scores


def run(
    config: FrozenRankingConfig,
    output: Path,
    evidence: dict[str, SplitEvidence],
    profile: PiProfile,
    environment: Mapping[str, str],
) -> Path:
    from alphaapollo.reasoning.agents.external.agents.pi import probe_pi_cli_version
    from examples.bio.pi_audit import GeneDiscoveryPiAuditConfig

    version = probe_pi_cli_version()
    if version != config.runtime.pi_version:
        raise RuntimeError(
            f"frozen ranking requires Pi {config.runtime.pi_version}, found {version}"
        )
    output.mkdir(parents=True, mode=0o700)
    profile_directory = profile.stage(output / "pi")
    environment = {**environment, "PI_CODING_AGENT_DIR": str(profile_directory)}
    run_id = f"bio-k562-{'' if config.subset is None else 'subset-'}{uuid4().hex}"
    audit = GeneDiscoveryPiAuditConfig(enabled=config.runtime.audit).start(output)
    (output / "episodes").mkdir(mode=0o700)
    write_json(output / "resolved-config.json", config.sealed())
    index = {}
    with ThreadPoolExecutor(max_workers=config.runtime.concurrency) as pool:
        futures = {
            split: [
                pool.submit(run_episode, config, output, bank, i, audit, profile, environment)
                for i in range(len(bank.hallmarks))
            ]
            for split, bank in evidence.items()
        }
        for split, bank in evidence.items():
            columns = [future.result() for future in futures[split]]
            matrices = {METHOD: np.column_stack(columns), "state_refit": bank.state}
            path = output / f"{split}-predictions.npz"
            with path.open("xb") as stream:
                np.savez_compressed(stream, ids=bank.ids, hallmarks=bank.hallmarks, **matrices)
            index[split] = {"sha256": sha256(path), "methods": list(matrices)}
    seal = output / "prediction-seal.json"
    content = {
        "schema_version": 2,
        "run_id": run_id,
        "pi_version": version,
        "pi_profile": profile.provenance,
        "config_sha256": sha256(output / "resolved-config.json"),
        "audit_directory": str(audit.relative_to(output)) if audit else None,
        "splits": index,
    }
    if config.subset is not None:
        content["subset"] = sealed_subset(evidence)
    write_json(seal, content)
    return seal


def sealed_subset(evidence: Mapping[str, SplitEvidence]) -> dict:
    """Name the exact tasks of a smoke-test run so it cannot pass for the full benchmark."""
    return {
        "hallmarks": {split: list(bank.hallmarks) for split, bank in evidence.items()},
        "episodes": sum(len(bank.hallmarks) for bank in evidence.values()),
    }
