"""Small deterministic MCP perception service used by the LIBERO demo."""

from __future__ import annotations

import argparse


def build_server(*, host: str = "127.0.0.1", port: int = 8003):
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - exercised in the demo env
        raise SystemExit("install AlphaApollo with the [mcp] extra first") from exc

    server = FastMCP("alphaapollo-demo-perception", host=host, port=port)

    @server.tool()
    def segment(
        query: str,
        observation: dict | None = None,
        point: list[float] | None = None,
        min_score: float = 0.0,
    ) -> dict:
        del observation, point
        return {
            "items": [
                {
                    "label": query,
                    "score": max(0.0, min(1.0, float(min_score))),
                    "mask_ref": "demo://mask/placeholder",
                }
            ]
        }

    @server.tool()
    def detect_objects(
        observation: dict | None = None,
        query: str | None = None,
        min_score: float = 0.0,
    ) -> dict:
        del observation
        return {
            "items": [
                {
                    "label": query or "object",
                    "score": max(0.0, min(1.0, float(min_score))),
                    "box": [0.0, 0.0, 1.0, 1.0],
                }
            ]
        }

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8003)
    args = parser.parse_args()
    build_server(host=args.host, port=args.port).run(transport="streamable-http")


if __name__ == "__main__":
    main()
