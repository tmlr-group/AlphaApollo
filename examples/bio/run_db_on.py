"""Run one real archived four-cell zero-shot DB-on task through Apollo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alphaapollo.domains.bio.db_on import DBOnRuntime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cell", choices=("K562", "RPE1", "HepG2", "Jurkat"), required=True)
    parser.add_argument("--split", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--hallmark", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    runtime = DBOnRuntime(args.config)
    if args.validate_only:
        print(json.dumps(runtime.public_task(args.cell, args.split, args.hallmark)))
        runtime.close()
        return
    with runtime:
        result = runtime.run(
            cell=args.cell, split=args.split, hallmark=args.hallmark, output=args.out.resolve()
        )
    print(json.dumps({k: v for k, v in result.items() if k != "scores"}))


if __name__ == "__main__":
    main()
