"""Run Pi on bounded evidence receipts and seal every complete ranking."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import numpy as np

from alphaapollo.reasoning.agents import AgentTask
from alphaapollo.reasoning.agents.external.agents.pi import probe_pi_cli_version
from examples.bio.agent import build_bio_external_agent_runtime
from examples.bio.gene_discovery import _pi_network_environment
from examples.bio.pi_audit import GeneDiscoveryPiAuditConfig

from .config import FrozenRankingConfig, sha256
from .evidence import SplitEvidence

METHOD = "pi_qwen_apollo"
PROMPT = (
    "Complete the PerturbHD ranking for this task. Use the apollo_action tool. "
    "Call each listed query action once to obtain its evidence receipt. "
    "Then call finalize. After acceptance, reply Complete. "
    "Apollo applies the frozen TRAIN mapper and submits the numeric ranking."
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
) -> np.ndarray:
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
            "thinking": runtime_config.reasoning_effort,
            "timeout_s": runtime_config.timeout_s,
            "audit_directory": audit,
            "env": _pi_network_environment(),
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


def run(config: FrozenRankingConfig, output: Path, evidence: dict[str, SplitEvidence]) -> Path:
    version = probe_pi_cli_version()
    if version != config.runtime.pi_version:
        raise RuntimeError(
            f"frozen ranking requires Pi {config.runtime.pi_version}, found {version}"
        )
    output.mkdir(parents=True, mode=0o700)
    run_id = f"bio-k562-{uuid4().hex}"
    audit = GeneDiscoveryPiAuditConfig(enabled=config.runtime.audit).start(output)
    (output / "episodes").mkdir(mode=0o700)
    write_json(output / "resolved-config.json", config.model_dump(mode="json"))
    index = {}
    with ThreadPoolExecutor(max_workers=config.runtime.concurrency) as pool:
        futures = {
            split: [
                pool.submit(run_episode, config, output, bank, i, audit)
                for i in range(len(bank.hallmarks))
            ]
            for split, bank in evidence.items()
        }
        for split, bank in evidence.items():
            columns = [future.result() for future in futures[split]]
            matrices = {METHOD: np.column_stack(columns), "state_refit": bank.state, **bank.legacy}
            path = output / f"{split}-predictions.npz"
            with path.open("xb") as stream:
                np.savez_compressed(stream, ids=bank.ids, hallmarks=bank.hallmarks, **matrices)
            index[split] = {"sha256": sha256(path), "methods": list(matrices)}
    seal = output / "prediction-seal.json"
    write_json(
        seal,
        {
            "schema_version": 1,
            "run_id": run_id,
            "pi_version": version,
            "config_sha256": sha256(output / "resolved-config.json"),
            "audit_directory": str(audit.relative_to(output)) if audit else None,
            "splits": index,
        },
    )
    return seal
