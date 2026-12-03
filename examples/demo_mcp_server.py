# A sample MCP server to test out the new MCP tools feature

from mcp.server.mcpserver import MCPServer

server = MCPServer("demo")

@server.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

@server.tool()
def echo(message: str) -> str:
    """Echo back the message."""
    return message

@server.tool()
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

@server.tool()
def divide(a: float, b: float) -> float:
    """Divide a by b."""
    return a / b

if __name__ == "__main__":
    server.run()
