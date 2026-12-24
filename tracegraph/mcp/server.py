"""JSON-RPC 2.0 Model Context Protocol (MCP) server with least-privilege security."""

from __future__ import annotations

import json
from typing import Any

from tracegraph.mcp.security import (
    PolicyViolationError,
    ToolDefinition,
    ToolPolicyEngine,
)
from tracegraph.telemetry import TelemetryRecorder


class MCPServer:
    """MCP JSON-RPC 2.0 server supporting initialize, tools/list, and tools/call."""

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(
        self,
        server_name: str = "tracegraph-mcp",
        server_version: str = "0.1.0",
        policy_engine: ToolPolicyEngine | None = None,
        telemetry: TelemetryRecorder | None = None,
    ) -> None:
        self.server_name = server_name
        self.server_version = server_version
        self.policy = policy_engine or ToolPolicyEngine()
        self.telemetry = telemetry
        self._tools: dict[str, ToolDefinition] = {}

    def register_tool(self, tool: ToolDefinition, allow: bool = True) -> None:
        self._tools[tool.name] = tool
        if allow:
            self.policy.allow_tool(tool.name)

    def get_tool(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            tool.to_mcp_descriptor()
            for name, tool in sorted(self._tools.items())
            if self.policy.is_allowed(name)
        ]

    @staticmethod
    def _error_response(
        req_id: Any,
        code: int,
        message: str,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        err: dict[str, Any] = {"code": code, "message": message}
        if data:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    @staticmethod
    def _result_response(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def handle_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            return self._error_response(None, -32600, "Invalid Request: expected JSON object.")

        req_id = payload.get("id")
        if payload.get("jsonrpc") != "2.0":
            return self._error_response(req_id, -32600, "Invalid Request: jsonrpc must be '2.0'.")

        method = payload.get("method")
        params = payload.get("params") or {}
        if not isinstance(method, str):
            return self._error_response(req_id, -32600, "Invalid Request: method must be a string.")
        if not isinstance(params, dict):
            return self._error_response(req_id, -32602, "Invalid Params: params must be an object.")

        if method == "initialize":
            return self._result_response(
                req_id,
                {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": self.server_name,
                        "version": self.server_version,
                    },
                },
            )

        if method == "tools/list":
            return self._result_response(req_id, {"tools": self.list_tools()})

        if method == "tools/call":
            return self._handle_tool_call(req_id, params)

        return self._error_response(req_id, -32601, f"Method not found: {method}")

    def _handle_tool_call(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}
        meta = params.get("_meta") or {}
        approval_token = params.get("approval_token") or meta.get("approval_token")
        run_id = params.get("run_id") or meta.get("run_id")

        if not isinstance(tool_name, str) or not tool_name:
            return self._error_response(req_id, -32602, "Invalid Params: 'name' is required.")
        if not isinstance(arguments, dict):
            return self._error_response(
                req_id, -32602, "Invalid Params: 'arguments' must be an object."
            )

        tool = self._tools.get(tool_name)

        def _execute() -> dict[str, Any]:
            self.policy.authorize_call(
                tool=tool,
                tool_name=tool_name,
                arguments=arguments,
                approval_token=approval_token,
                run_id=run_id,
            )
            assert tool is not None
            output = tool.handler(arguments)
            text_out = output if isinstance(output, str) else json.dumps(output, sort_keys=True)
            return {
                "content": [{"type": "text", "text": text_out}],
                "isError": False,
                "structuredContent": output if isinstance(output, dict) else {"value": output},
            }

        try:
            if self.telemetry and run_id:
                with self.telemetry.start_span(
                    run_id=str(run_id),
                    name=f"mcp.tool.{tool_name}",
                    attributes={
                        "mcp.tool": tool_name,
                        "mcp.access_level": tool.access_level.value if tool else "unknown",
                    },
                ) as span:
                    try:
                        result = _execute()
                    except PolicyViolationError as exc:
                        if exc.code == -32003:
                            span.attributes["security.injection_blocked"] = True
                        raise
            else:
                result = _execute()
        except PolicyViolationError as exc:
            return self._error_response(req_id, exc.code, exc.message, exc.data)
        except Exception as exc:
            return self._error_response(req_id, -32603, f"Tool execution error: {exc}")

        return self._result_response(req_id, result)

    @staticmethod
    def format_sse_message(response: dict[str, Any]) -> str:
        """Format a JSON-RPC response as an SSE event frame."""
        return f"event: message\ndata: {json.dumps(response)}\n\n"
