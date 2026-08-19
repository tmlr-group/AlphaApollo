"""Protocol-only MCP VLA fixture used by the LIBERO demo.

The service answers the ``vla_act`` wire contract with zero actions: it never
looks at the observation and the arm never moves, so no sequence of calls can
advance a task. It exists to exercise the transport, the request/response
shapes, and the environment's turn and step accounting without a GPU.

Use ``pi05_vla_server.py`` for a real policy; the response contract is the same
structured mapping the native MCP provider parses.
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
        """Return ``max_actions`` zero actions regardless of the observation.

        ``max_actions`` is honoured so the caller's step accounting matches a
        real policy's; the values are always zero, so the fixture cannot make
        progress and cannot complete a task.
        """

        del observation
        count = max(1, int(max_actions))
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
            "metadata": {"mode": "placeholder", "actions_returned": count},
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
