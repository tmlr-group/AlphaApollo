"""Freeze a real run into a replay bundle.

A replay bundle is how the demo survives a venue with no GPU and no network:
it is a real historical run, not a mock, so what it shows was actually
produced once (design.md 10).

Scaffold: no implementation.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("replay bundles are a v2 scaffold; see design.md 10")


if __name__ == "__main__":
    main()
