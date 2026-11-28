"""Original percentile fusion and count-weighted STATE append policy."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .inputs import FrozenCell, require, sha


def save(path: Path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def percentiles(values, present):
    ranked = np.full(len(values), -2.0)
    ranked[present] = rankdata(values[present], method="average") / int(present.sum())
    return ranked


class Episode:
    def __init__(self, cell: FrozenCell, split: int, hallmark: str, output: Path, append):
        self.problem = cell.problem(split, hallmark)
        self.cell, self.split, self.hallmark = cell, split, hallmark
        self.ids = self.problem["candidate_ids"]
        self.rows = {gene: i for i, gene in enumerate(self.ids)}
        rows = np.array([cell.rows[gene] for gene in self.ids])
        bank, head = cell.bank, cell.heads[split]
        column = cell.hallmarks.index(hallmark)
        self.x = bank["state_features"][rows].astype(np.float64)
        self.present = bank["state_available"][rows].astype(bool)
        db_present = bank["database_available"][rows].astype(bool)
        require(self.present.any() and db_present.any(), "missing frozen source coverage")
        self.beta = head["state_coefficients"][column]
        self.intercept = float(head["state_intercept"][column])
        # Match the archived matrix projection before selecting this Hallmark column.
        db_raw = bank["database_features"][rows] @ head["database_coefficients"].T
        db_raw += head["database_intercept"]
        require(
            np.isfinite(self.x[self.present]).all() and np.isfinite(db_raw[db_present]).all(),
            "nonfinite frozen source evidence",
        )
        self.db = percentiles(db_raw[:, column], db_present)
        self.weight = cell.weights[split]
        self.cells = self.present.astype(int) * 64
        self.calls = self.successes = self.queries = 0
        self.accepted_calls = []
        self.final = False
        self.append_state = append
        self.output = output
        output.mkdir(parents=True, exist_ok=False)
        self.initial = self.ranking()
        save(output / "problem.json", self.problem)

    def ranking(self):
        raw = np.zeros(len(self.ids))
        raw[self.present] = self.x[self.present] @ self.beta + self.intercept
        result = percentiles(raw, self.present)
        both = self.present & (self.db > 0)
        result[both] += self.weight * (self.db[both] - 0.5)
        return result

    def top(self, scores, limit):
        positions = np.argsort(-scores, kind="stable")[:limit]
        return [
            {
                "candidate": self.ids[i],
                "score": round(float(scores[i]), 6),
                "database_percentile": round(float(self.db[i]), 6),
            }
            for i in positions
        ]

    def frame(self):
        return {
            **({"cell": self.problem["cell_line"]} if self.problem["cell_line"] != "K562" else {}),
            "hallmark": self.hallmark,
            "split": self.split,
            "top": self.top(self.ranking(), 35),
            "successful_appends": self.successes,
            "database_queried": self.queries > 0,
            "remaining_calls": 3 - self.calls,
        }

    def call(self, action, candidates):
        require(not self.final, "episode already finalized")
        require(
            action == "state_predict" or not candidates,
            "candidate list is only valid for state_predict",
        )
        if action == "query_database":
            self.queries += 1
            result = {
                "snapshot": "verified_curated_numeric_readout",
                "weight": self.weight,
                "top": self.top(self.db, 30),
            }
        elif action == "finalize":
            require(
                self.queries > 0 and self.successes > 0,
                "query the frozen database and complete a QC-passing STATE append first",
            )
            scores = self.ranking()
            np.savez_compressed(
                self.output / "ranking.npz", ids=self.ids, initial=self.initial, final=scores
            )
            save(
                self.output / "episode.json",
                {
                    "problem": self.problem,
                    "append_calls": self.successes,
                    "append_attempts": self.calls,
                    "accepted_append_indices": self.accepted_calls,
                    "database_queries": self.queries,
                    "database_weight": self.weight,
                    "ranking_sha256": sha(self.output / "ranking.npz"),
                    "test_labels_read": False,
                },
            )
            self.final = True
            result = {"final": True, "append_calls": self.successes}
        else:
            require(action == "state_predict", "unknown action")
            result = self.append(candidates)
        with (self.output / "tool-receipts.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {"action": action, "candidates": candidates, "result": result}, allow_nan=False
                )
                + "\n"
            )
        return result

    def append(self, genes):
        require(
            isinstance(genes, list)
            and 1 <= len(genes) <= 5
            and all(isinstance(gene, str) for gene in genes)
            and len(set(genes)) == len(genes),
            "select one to five distinct candidates",
        )
        rows = np.array([self.rows.get(gene, -1) for gene in genes])
        require(
            np.all(rows >= 0) and np.all(self.present[rows]), "select supported TEST candidates"
        )
        require(self.calls < 3 and np.all(self.cells[rows] + 64 <= 256), "append budget exhausted")
        self.calls += 1
        folder = self.output / f"append-{self.calls}"
        folder.mkdir()
        # This is the original archive's seed; run IDs never change scientific sampling.
        identity = f"split-{self.split}-{self.hallmark}"
        seed = int.from_bytes(
            hashlib.sha256(f"{identity}:state-append:{self.calls}".encode()).digest()[:4], "big"
        )
        save(folder / "request.json", {"genes": genes, "cells": 64, "seed": seed})
        before = self.ranking()
        delta, receipt = self.append_state(self.cell, genes, seed, folder)
        require(
            delta.shape == (len(genes), len(self.cell.features)) and np.isfinite(delta).all(),
            "invalid STATE expression deltas",
        )
        np.save(folder / "deltas.npy", delta, allow_pickle=False)
        save(
            folder / "receipt.json",
            {
                **receipt,
                "qc": "passed",
                "seed": seed,
                "candidates": genes,
                "predicted_cells_per_candidate": 64,
                "controls": 64,
                "deltas_sha256": sha(folder / "deltas.npy"),
            },
        )
        old = self.cells[rows]
        self.x[rows] = (self.x[rows] * old[:, None] + delta * 64) / (old + 64)[:, None]
        self.cells[rows] += 64
        self.successes += 1
        self.accepted_calls.append(self.calls)
        after = self.ranking()
        rb, ra = rankdata(-before, method="min"), rankdata(-after, method="min")
        result = {
            "qc": "passed",
            "append": self.calls,
            "updated_candidates": [
                {
                    "candidate": gene,
                    "rank_before": int(rb[i]),
                    "rank_after": int(ra[i]),
                    "score_before": float(before[i]),
                    "score_after": float(after[i]),
                }
                for gene, i in zip(genes, rows, strict=True)
            ],
            "rank_positions_changed": int(np.count_nonzero(rb != ra)),
            "remaining_calls": 3 - self.calls,
        }
        save(folder / "merge.json", result)
        return {**result, "top": self.top(after, 20)}
