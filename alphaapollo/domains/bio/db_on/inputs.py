"""Admit archived zero-shot features and TRAIN-frozen readouts without refitting."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import yaml
from alphacore.environments.bio.state_model import load_state_model_binding
from pydantic import BaseModel, ConfigDict, Field

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
CELLS = ("K562", "RPE1", "HepG2", "Jurkat")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class File(Settings):
    path: Path
    sha256: Digest

    def resolve(self, root: Path) -> Path:
        path = (root / self.path).resolve(strict=True)
        require(sha(path) == self.sha256, f"artifact SHA-256 mismatch: {path}")
        return path


class Cell(Settings):
    state_config: File
    policy: File
    binding: File
    database_manifest: File
    initial_features: File


class Deployment(Settings):
    version: Literal[1] = 1
    cells: dict[Literal["K562", "RPE1", "HepG2", "Jurkat"], Cell]
    gpu: str
    pi_agent_dir: Path
    model: str = "qwen-gateway/qwen3.8-27b-fp8"
    timeout_s: float = Field(default=720, gt=0)
    max_tool_attempts: int = Field(default=12, ge=5, le=100)
    memory_gib: int = Field(default=8, gt=0)
    min_free_gib: int = Field(default=6, gt=0)


class FrozenCell:
    def __init__(self, name: str, cell: Cell, root: Path):
        state_path = cell.state_config.resolve(root)
        self.config = yaml.safe_load(state_path.read_text())
        cfg, dataset = self.config["state"], self.config["dataset"]
        expected_dataset = {
            "K562": "replogle_k562_essential_full",
            "RPE1": "replogle_rpe1_essential_full",
            "HepG2": "nadig_hepg2_essential_full",
            "Jurkat": "nadig_jurkat_essential_full",
        }
        require(
            dataset["id"] == expected_dataset[name] and dataset.get("cell_line", name) == name,
            "archive cell identity changed",
        )
        require(
            cfg["mode"] == "zero-shot" and cfg["arc_state_version"] == "0.11.1",
            "four-cell DB-on requires zero-shot STATE 0.11.1",
        )
        require(
            cfg["cells_per_candidate"] == cfg["control_cells"] == 64 and cfg["seed"] == 42,
            "initial STATE recipe must use 64 cells, 64 controls and seed 42",
        )
        self.name = name
        self.binding = load_state_model_binding(cell.binding.resolve(root))
        spec = self.binding.model_spec
        require(
            spec.mode == "zero-shot"
            and spec.cell_context == name.lower()
            and spec.checkpoint_sha256 == cfg["checkpoint_sha256"],
            "runtime model differs from archived zero-shot checkpoint",
        )
        self.basal = Path(cfg["basal"])
        require(sha(self.basal) == cfg["basal_sha256"], "archived basal matrix changed")
        axes_path = Path(dataset["inputs"]) / "public-axes.json"
        require(sha(axes_path) == dataset["axes_sha256"], "official public axes changed")
        self.axes = json.loads(axes_path.read_text())
        require(len(self.axes["hallmarks"]) == 50, "expected all 50 frozen Hallmarks")
        for split in ("1", "2", "3"):
            axis = self.axes["splits"][split]
            require(
                len(axis["test"]) == dataset["test_candidates"]
                and len(set(axis["test"])) == len(axis["test"])
                and len(axis["train"]) == dataset["train_candidates"]
                and set(axis["test"]).isdisjoint(axis["train"]),
                f"invalid original TRAIN/TEST axis: {name} split {split}",
            )
        policy_path = cell.policy.resolve(root)
        self.policy = json.loads(policy_path.read_text())
        require(
            self.policy["stage"] == "train_fit_only" and self.policy["test_outcomes_read"] is False,
            "readout is not TRAIN-only",
        )
        cell.database_manifest.resolve(root)
        if "database_manifest_sha256" in self.policy:
            require(
                self.policy["database_manifest_sha256"] == cell.database_manifest.sha256,
                "database snapshot differs from frozen policy",
            )
        if "state_config_sha256" in self.policy:
            require(
                self.policy["state_config_sha256"] == cell.state_config.sha256,
                "STATE configuration differs from frozen policy",
            )
        bank_path = policy_path.parent / "joined-features.npz"
        require(sha(bank_path) == self.policy["source_sha256"], "frozen joined features changed")
        with np.load(bank_path, allow_pickle=False) as bank:
            self.bank = {key: bank[key] for key in bank.files}
        self.hallmarks = self.bank["hallmarks"].tolist()
        require(self.hallmarks == self.axes["hallmarks"], "readout Hallmark order changed")
        self.features = self.bank["state_feature_genes"].tolist()
        self.rows = {gene: i for i, gene in enumerate(self.bank["genes"].tolist())}
        require(len(self.rows) == len(self.bank["genes"]), "duplicate frozen feature rows")
        # Reusing the original scout is permitted only with its exact expression deltas.
        with np.load(cell.initial_features.resolve(root), allow_pickle=False) as initial:
            require(
                initial["feature_genes"].tolist() == self.features, "scout feature axis changed"
            )
            scout_genes, scout_features = initial["genes"], initial["features"]
            for i, gene in enumerate(scout_genes):
                row = self.rows[str(gene)]
                require(bool(self.bank["state_available"][row]), "scout coverage changed")
                np.testing.assert_array_equal(scout_features[i], self.bank["state_features"][row])
        self.heads = {}
        self.weights = {}
        for split_policy in self.policy["splits"]:
            split = split_policy["split"]
            require(split in (1, 2, 3) and split not in self.heads, "invalid frozen split policy")
            require(
                split_policy["database_weight"] > 0
                and split_policy["enabled_sources"] == ["state", "database"]
                and "evo2" in split_policy["disabled_sources"],
                "expected frozen DB-on policy",
            )
            head_path = policy_path.parent / f"frozen-heads-{split}.npz"
            require(sha(head_path) == split_policy["heads_sha256"], "frozen mapper changed")
            with np.load(head_path, allow_pickle=False) as head:
                self.heads[split] = {key: head[key] for key in head.files}
            require(
                self.heads[split]["hallmarks"].tolist() == self.hallmarks,
                "frozen mapper Hallmark axis changed",
            )
            self.weights[split] = split_policy["database_weight"]
        require(set(self.heads) == {1, 2, 3}, "expected three official split readouts")

    def problem(self, split: int, hallmark: str) -> dict:
        require(split in self.heads and hallmark in self.hallmarks, "unknown archived task")
        return {
            "cell_line": self.name,
            "dataset_id": self.config["dataset"]["id"],
            "official_split": split,
            "hallmark": hallmark,
            "candidate_ids": self.axes["splits"][str(split)]["test"],
            "mode": "zero-shot",
            "initial_cells_per_candidate": 64,
            "control_cells": 64,
            "database_weight": self.weights[split],
            "evo2": False,
        }
