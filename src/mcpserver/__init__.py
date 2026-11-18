"""GitHub MCP server and guarded LangGraph client."""


def main() -> None:
    """Run the GitHub MCP server over stdio."""
    from mcpserver.mcp_github_server import main as run_server

    run_server()
