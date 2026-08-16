"""Small deterministic MCP VLA service used by the LIBERO demo.

Replace ``vla_act`` with the deployed policy call when connecting a real VLA;
the wire contract is intentionally the same structured mapping used by the
native MCP provider.
"""

from __future__ import annotations

import argparse


def build_server(*, host: str = "127.0.0.1", port: int = 8002):
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - exercised in the demo env
        raise SystemExit("install AlphaApollo with the [mcp] extra first") from exc

    server = FastMCP("alphaapollo-demo-vla", host=host, port=port)

    @server.tool()
    def vla_act(
        instruction: str,
        observation: dict | None = None,
        max_actions: int = 1,
    ) -> dict:
        del observation
        count = max(1, min(int(max_actions), 1))
        return {
            "actions": [
                {
                    "kind": "continuous",
                    "arguments": {"values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                    "provenance": {"service": "demo-vla", "instruction": instruction},
                }
                for _ in range(count)
            ],
            "provider": "demo-vla",
            "model": "deterministic-demo",
            "metadata": {"mode": "placeholder"},
        }

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8002)
    args = parser.parse_args()
    build_server(host=args.host, port=args.port).run(transport="streamable-http")


if __name__ == "__main__":
    main()
