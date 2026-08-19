"""Protocol-only MCP perception fixture used by the LIBERO demo.

Both tools answer with an empty ``items`` list: a well-formed "nothing found".
The fixture reads no pixels, so any detection it invented would confirm
whatever the planner asked about and turn the demo's verification channel into
an echo of the query. An empty result keeps the planner's verification honest
while still exercising the transport and the response shape.

``min_score`` is accepted because the perception tool always sends it; with no
candidates to filter it has nothing to do here. Use ``sam3_hf_server.py`` for a
service that actually looks at the frame.
"""

from __future__ import annotations

import argparse


def build_server(*, host: str = "127.0.0.1", port: int = 8003):
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - exercised in the demo env
        raise SystemExit("install AlphaApollo with the [mcp] extra first") from exc

    server = FastMCP("alphaapollo-demo-perception", host=host, port=port)

    def _nothing_found(query: str, min_score: float) -> dict:
        return {
            "items": [],
            "provider": "demo-perception",
            "model": "deterministic-demo",
            "metadata": {
                "mode": "placeholder",
                "query": query,
                "min_score": max(0.0, min(1.0, float(min_score))),
                "note": "fixture service; no frame was read and nothing is detected",
            },
        }

    @server.tool()
    def segment(
        query: str,
        observation: dict | None = None,
        point: list[float] | None = None,
        min_score: float = 0.0,
    ) -> dict:
        """Report that nothing matching ``query`` was found."""

        del observation, point
        return _nothing_found(query, min_score)

    @server.tool()
    def detect_objects(
        observation: dict | None = None,
        query: str | None = None,
        min_score: float = 0.0,
    ) -> dict:
        """Report that nothing matching ``query`` was found."""

        del observation
        return _nothing_found(query or "object", min_score)

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8003)
    args = parser.parse_args()
    build_server(host=args.host, port=args.port).run(transport="streamable-http")


if __name__ == "__main__":
    main()
