"""Download the pinned STATE and Evo 2 revisions, and verify them.

Pinned means a revision and a SHA-256, checked after download and before
anything uses the weights (design.md 5.4). Both are reachable from here
today without a proxy -- STATE via ModelScope, and the Tahoe plates via
Arc's public GCS bucket -- see examples/bio/README.md for the routes that
work and the Hugging Face one that does not.

Scaffold: no implementation.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("model download is a v2 scaffold; see design.md 5.4")


if __name__ == "__main__":
    main()
