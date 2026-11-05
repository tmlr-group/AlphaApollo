"""Calculator tools for the ReAct example."""

from mcp.server.fastmcp import FastMCP

server = FastMCP("react-example")


@server.tool()
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


@server.tool()
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


if __name__ == "__main__":
    server.run(transport="stdio")
