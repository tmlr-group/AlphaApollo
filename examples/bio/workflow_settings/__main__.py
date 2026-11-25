"""Print the configuration catalog or generate the offline Bio editor."""

import argparse
import json
from pathlib import Path

from .catalog import build_catalog
from .page import render_page


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, help="write a self-contained editor to this path")
    args = parser.parse_args()
    catalog = build_catalog()
    if args.html is None:
        print(json.dumps(catalog, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        args.html.write_text(render_page(catalog), encoding="utf-8")
        print(args.html)


if __name__ == "__main__":
    main()
