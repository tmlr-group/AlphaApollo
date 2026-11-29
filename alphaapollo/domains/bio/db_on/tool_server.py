"""Expose the original archived Apollo action schema through standard MCP stdio."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from urllib.request import Request, urlopen

from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["state_predict", "query_database", "finalize"]},
        "candidates": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
    },
    "required": ["action"],
    "additionalProperties": False,
}


async def main():
    endpoint = sys.argv[1]
    server = Server("apollo-bio-db-on")

    @server.list_tools()
    async def tools():
        return [
            Tool(
                name="apollo_action",
                description=(
                    "Append validated STATE evidence, query frozen database scores, "
                    "or finalize. Follow the supplied action contract."
                ),
                inputSchema=SCHEMA,
            )
        ]

    @server.call_tool()
    async def call(name, arguments):
        if name != "apollo_action":
            raise ValueError("unknown tool")
        request = Request(
            endpoint,
            data=json.dumps(arguments).encode(),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + os.environ["ALPHAAPOLLO_DB_ON_TOKEN"],
            },
        )
        with urlopen(request, timeout=920) as response:
            result = response.read().decode()
        return [TextContent(type="text", text=result)]

    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
