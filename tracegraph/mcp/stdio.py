"""Stdio JSON-RPC 2.0 transport for the TraceGraph MCP server."""

from __future__ import annotations

import json
import sys
from typing import TextIO

from tracegraph.mcp.security import ToolAccessLevel, ToolDefinition
from tracegraph.mcp.server import MCPServer


def build_default_mcp_server() -> MCPServer:
    """Create a standalone MCP server with default read-only and write tools."""
    server = MCPServer()
    server.register_tool(
        ToolDefinition(
            name="health_check",
            description="Return server health status.",
            access_level=ToolAccessLevel.READ_ONLY,
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=lambda _args: {"status": "ok"},
        )
    )
    return server


def serve_stdio(
    server: MCPServer,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> None:
    """Read newline-delimited JSON-RPC requests from stdin and write responses to stdout."""
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            response = MCPServer._error_response(None, -32700, f"Parse error: {exc}")
        else:
            response = server.handle_request(payload)
        out_stream.write(json.dumps(response) + "\n")
        out_stream.flush()


def main() -> None:
    serve_stdio(build_default_mcp_server())


if __name__ == "__main__":
    main()
