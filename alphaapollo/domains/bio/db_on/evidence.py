"""Reopen complete DB-on episodes and reconstruct rankings from frozen raw evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np

from .episode import percentiles
from .inputs import FrozenCell, require, sha


def reduce_matrix(path: Path, cell: FrozenCell, genes: list[str]):
    data = ad.read_h5ad(path)
    require(data.var_names.tolist() == cell.features, "STATE feature order mismatch")
    labels = data.obs["gene"].astype(str).to_numpy()
    values = np.asarray(data.obsm["X_hvg"], dtype=np.float32)
    require(
        values.shape == (len(labels), len(cell.features))
        and np.isfinite(values).all()
        and set(labels) == set(genes) | {"non-targeting"},
        "invalid STATE populations",
    )
    controls = values[labels == "non-targeting"]
    rows = [values[labels == gene] for gene in genes]
    require(
        len(controls) == 64 and all(len(row) == 64 for row in rows),
        "STATE must return 64 cells per candidate and 64 paired controls",
    )
    return np.stack([row.mean(axis=0) - controls.mean(axis=0) for row in rows])


def read_episode(cell: FrozenCell, split: int, hallmark: str, output: Path):
    expected = cell.problem(split, hallmark)
    record = json.loads((output / "episode.json").read_text())
    require(
        record["problem"] == expected and record["test_labels_read"] is False,
        "episode task identity or label boundary changed",
    )
    ranking = output / "ranking.npz"
    require(sha(ranking) == record["ranking_sha256"], "saved episode ranking changed")
    ids = expected["candidate_ids"]
    rows = [cell.rows[gene] for gene in ids]
    bank, head = cell.bank, cell.heads[split]
    column = cell.hallmarks.index(hallmark)
    available = bank["state_available"][rows].astype(bool)
    db_available = bank["database_available"][rows].astype(bool)
    x = bank["state_features"][rows].astype(np.float64)
    db_raw = bank["database_features"][rows] @ head["database_coefficients"].T
    db_raw += head["database_intercept"]
    db = percentiles(db_raw[:, column], db_available)
    weight = cell.weights[split]
    require(record["database_weight"] == weight, "database weight changed")

    def project(values):
        raw = np.zeros(len(ids))
        raw[available] = values[available] @ head["state_coefficients"][column]
        raw[available] += float(head["state_intercept"][column])
        result = percentiles(raw, available)
        both = available & (db > 0)
        result[both] += weight * (db[both] - 0.5)
        return result

    initial = project(x)
    calls = record["append_calls"]
    require(type(calls) is int and 1 <= calls <= 3, "invalid accepted append count")
    attempts, accepted = record["append_attempts"], record["accepted_append_indices"]
    require(
        type(attempts) is int
        and calls <= attempts <= 3
        and len(accepted) == calls
        and sorted(set(accepted)) == accepted
        and all(type(i) is int and 1 <= i <= attempts for i in accepted)
        and sorted(p.name for p in output.glob("append-*"))
        == [f"append-{i}" for i in range(1, attempts + 1)],
        "missing or extra append attempt records",
    )
    counts = available.astype(int) * 64
    lookup = {gene: i for i, gene in enumerate(ids)}
    for call in accepted:
        folder = output / f"append-{call}"
        request = json.loads((folder / "request.json").read_text())
        receipt = json.loads((folder / "receipt.json").read_text())
        genes = request["genes"]
        seed = int.from_bytes(
            hashlib.sha256(f"split-{split}-{hallmark}:state-append:{call}".encode()).digest()[:4],
            "big",
        )
        require(
            1 <= len(genes) <= 5
            and len(set(genes)) == len(genes)
            and all(gene in lookup and available[lookup[gene]] for gene in genes),
            "append contains unsupported candidates",
        )
        ix = [lookup[gene] for gene in genes]
        require(
            request["cells"] == receipt["predicted_cells_per_candidate"] == 64
            and request["seed"] == receipt["seed"] == seed
            and receipt["controls"] == 64
            and receipt["candidates"] == genes
            and receipt["qc"] == "passed"
            and receipt["checkpoint_sha256"] == cell.binding.checkpoint_sha256,
            "append identity, QC or budget changed",
        )
        raw = Path(receipt["predicted_cells"])
        require(sha(raw) == receipt["raw_sha256"], "STATE raw matrix changed")
        delta = np.load(folder / "deltas.npy", allow_pickle=False)
        require(sha(folder / "deltas.npy") == receipt["deltas_sha256"], "append delta changed")
        np.testing.assert_array_equal(delta, reduce_matrix(raw, cell, genes))
        old = counts[ix]
        require(np.all(old + 64 <= 256), "per-candidate append budget changed")
        x[ix] = (x[ix] * old[:, None] + delta * 64) / (old + 64)[:, None]
        counts[ix] += 64
    receipts = [
        json.loads(line) for line in (output / "tool-receipts.jsonl").read_text().splitlines()
    ]
    actions = [row["action"] for row in receipts]
    require(
        actions
        and actions[-1] == "finalize"
        and actions.count("finalize") == 1
        and actions.count("state_predict") == calls
        and actions.count("query_database") == record["database_queries"] > 0,
        "missing successful query/append/finalization receipts",
    )
    with np.load(ranking, allow_pickle=False) as saved:
        require(saved["ids"].tolist() == ids, "saved candidate axis changed")
        np.testing.assert_array_equal(saved["initial"], initial)
        np.testing.assert_array_equal(saved["final"], project(x))
        return saved["final"]


def read_unit(cells: dict[str, FrozenCell], deployment_sha: str, reference: dict):
    path = Path(reference["path"])
    require(sha(path) == reference["sha256"], "unit prediction seal changed")
    seal = json.loads(path.read_text())
    require(
        seal["status"] == "complete" and seal["deployment_sha256"] == deployment_sha,
        "unit is incomplete or uses another deployment",
    )
    public = seal["public"]
    cell = cells[public["cell_line"]]
    expected = cell.problem(public["official_split"], cell.hallmarks[0])
    expected.pop("hallmark")
    expected["hallmarks"] = cell.hallmarks
    require(
        public == expected and list(seal["episodes"]) == cell.hallmarks,
        "unit must contain the complete original candidate and Hallmark axes",
    )
    columns = []
    for hallmark, digest in seal["episodes"].items():
        output = path.parent / "episodes" / hallmark
        require(sha(output / "episode.json") == digest, "episode seal changed")
        columns.append(read_episode(cell, public["official_split"], hallmark, output))
    return public, np.column_stack(columns)
