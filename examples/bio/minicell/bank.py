"""Frozen STATE deltas and bounded, read-only diagnostics. No measured labels."""

import numpy as np

from .assets import frozen, read, require, verify_assets


def load_head(path):
    with np.load(path, allow_pickle=False) as head:
        return {key: head[key] for key in head.files}


def validate_bank(bank, head, axes):
    config = frozen()
    require(axes["test_ids"] == config["candidate_ids"], "Candidate axis changed")
    require(axes["phenotype_ids"] == config["phenotype_ids"], "Phenotype axis changed")
    require(len(axes["gene_ids"]) == len(set(axes["gene_ids"])) == 1694, "Gene axis changed")
    require(len(axes["train_ids"]) == len(set(axes["train_ids"])) == 60, "Mapper TRAIN changed")
    require(not set(axes["train_ids"]) & set(axes["test_ids"]), "Mapper TRAIN overlaps TEST")
    require(bank.shape == (100, 6, 1694) and np.isfinite(bank).all(), "Invalid bank")
    for key, shape in [
        ("x_mean", (1694,)),
        ("x_scale", (1694,)),
        ("coefficients", (50, 1694)),
        ("intercept", (50,)),
    ]:
        require(
            key in head and head[key].shape == shape and np.isfinite(head[key]).all(),
            "Invalid head: " + key,
        )
    require((head["x_scale"] > 0).all(), "Invalid head scale")


class EpisodeTools:
    def __init__(self, root, pheno):
        verify_assets(root, ["assets/axes.json", "assets/head.npz", "bank.npy"])
        self.axes = read(root / "assets/axes.json")
        self.ids = self.axes["test_ids"]
        self.genes = self.axes["gene_ids"]
        self.pi = self.axes["phenotype_ids"].index(pheno)
        self.pheno = pheno
        self.bank = np.load(root / "bank.npy", mmap_mode="r")
        self.head = load_head(root / "assets/head.npz")
        validate_bank(self.bank, self.head, self.axes)
        self.count = np.ones(100, dtype=int)
        self.round = 0

    def position(self, candidate):
        if candidate not in self.ids:
            raise ValueError("Candidate not in Mini_Cell")
        return self.ids.index(candidate)

    def delta(self, candidate):
        i = self.position(candidate)
        return self.bank[i, : self.count[i]].mean(axis=0)

    def mapped_blocks(self, i):
        d = self.bank[i, : self.count[i]]
        return ((d - self.head["x_mean"]) / self.head["x_scale"]) @ self.head["coefficients"][
            self.pi
        ] + self.head["intercept"][self.pi]

    def snapshot(self):
        rows = []
        for i, g in enumerate(self.ids):
            vals = self.mapped_blocks(i)
            rows.append(
                {
                    "gene": g,
                    "predicted_effect": float(vals.mean()),
                    "target_cells": int(8 * self.count[i]),
                    "block_sampling_sd": float(vals.std(ddof=1)) if len(vals) > 1 else None,
                }
            )
        return rows

    def append(self, candidates):
        if self.round >= 5:
            raise ValueError("Five-round limit")
        if len(candidates) != 4 or len(set(candidates)) != 4:
            raise ValueError("Exactly four distinct candidates required")
        positions = [self.position(g) for g in candidates]
        if any(self.count[i] >= 6 for i in positions):
            raise ValueError("Future block denied")
        for i in positions:
            self.count[i] += 1
        self.round += 1
        return {
            "round": self.round,
            "appended": candidates,
            "cells_per_candidate": 8,
            "logical_blocks": int(self.count.sum()),
        }

    def diagnostic(self, name, args):
        if set(args) - {"candidate", "genes", "limit"}:
            raise ValueError("Unknown fields / arbitrary artifact access denied")
        g = args["candidate"]
        i = self.position(g)
        d = self.delta(g)
        if name == "anndata_qc":
            return {
                "candidate": g,
                "granted_blocks": int(self.count[i]),
                "target_cells": int(8 * self.count[i]),
                "paired_control_cells_per_block": 64,
                "input_genes": 2000,
                "mapper_genes": 1694,
                "all_finite": bool(np.isfinite(d).all()),
                "scope": (
                    "validated predicted matrix coverage; no count-depth or mitochondrial "
                    "QC on log predictions"
                ),
            }
        if name == "feature_lookup":
            genes = args.get("genes", [])
            if not 1 <= len(genes) <= 10:
                raise ValueError("One to ten genes required")
            return {
                "candidate": g,
                "features": [{"gene": x, "in_mapper_axis": x in self.genes} for x in genes],
            }
        if name == "signed_gene_effects":
            limit = args.get("limit", 10)
            if type(limit) is not int or not 1 <= limit <= 10:
                raise ValueError("Limit1..10")
            idx = np.argsort(-np.abs(d), kind="stable")[:limit]
            return {
                "candidate": g,
                "scope": "predicted signed deltas in existing units; not DE tests or AUCell",
                "genes": [{"gene": self.genes[j], "delta": float(d[j])} for j in idx],
            }
        if name == "analysis_evidence_query":
            vals = self.mapped_blocks(i)
            return {
                "candidate": g,
                "pheno": self.pheno,
                "granted_block_effects": vals.tolist(),
                "granted_ordinals": list(range(int(self.count[i]))),
            }
        raise ValueError("Tool not permitted")
