"""Bind retained public four-cell DB-on archives to reviewed runtime images."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from alphaapollo.domains.bio.db_on.inputs import CELLS, sha


def pinned(path):
    return {"path": str(path.resolve()), "sha256": sha(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--bindings-root", type=Path, required=True)
    parser.add_argument("--pi-agent-dir", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cells = {}
    for name in CELLS:
        if name == "K562":
            root = args.archive_root / "k562-apollo-vc64-zero-shot-20261121"
            capture = args.archive_root / "k562-vc64-zero-shot-20261121"
            database = root / "train/completion.json"
        else:
            root = args.archive_root / "perturbhd-vc64-db-aligned-20261123" / name
            capture = args.archive_root / "perturbhd-vc64-other-lines-20261122" / name
            database = root.parent / "database/completion.json"
        cells[name] = {
            "state_config": pinned(capture / "state-only.yaml"),
            "policy": pinned(root / "train/frozen-policy.json"),
            "binding": pinned(args.bindings_root / f"state-zeroshot-{name.lower()}.yaml"),
            "database_manifest": pinned(database),
            "initial_features": pinned(capture / "capture/state-features.npz"),
        }
    config = {
        "version": 1,
        "cells": cells,
        "gpu": args.gpu,
        "pi_agent_dir": str(args.pi_agent_dir.resolve()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    print(args.out)


if __name__ == "__main__":
    main()
