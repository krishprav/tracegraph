"""Least-privilege MCP tool definitions, schema validation, and policy enforcement."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from tracegraph.mcp.approval import ApprovalTokenStore
from tracegraph.mcp.guardrails import PromptInjectionScanner


class ToolAccessLevel(StrEnum):
    """Privilege classification for MCP tools."""

    READ_ONLY = "read_only"
    WRITE = "write"


@dataclass
class ToolDefinition:
    """Registered MCP tool with privilege classification and JSON schema."""

    name: str
    description: str
    access_level: ToolAccessLevel
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]

    def to_mcp_descriptor(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": {
                "readOnlyHint": self.access_level == ToolAccessLevel.READ_ONLY,
                "accessLevel": self.access_level.value,
            },
        }


class PolicyViolationError(Exception):
    """Raised when a tool call violates policy, schema, approval, or injection checks."""

    def __init__(
        self,
        message: str,
        code: int = -32001,
        data: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.data = data or {}


def validate_arguments_against_schema(
    arguments: dict[str, Any],
    schema: dict[str, Any],
) -> list[str]:
    """Lightweight JSON Schema validator covering required, types, enums, and unknown keys."""
    errors: list[str] = []
    if not isinstance(arguments, dict):
        return ["arguments must be a JSON object"]

    properties = schema.get("properties", {})
    required = schema.get("required", [])
    additional_allowed = schema.get("additionalProperties", False)

    for req_field in required:
        if req_field not in arguments or arguments[req_field] is None:
            errors.append(f"Missing required argument: {req_field}")

    if not additional_allowed:
        for key in arguments:
            if key not in properties:
                errors.append(f"Unexpected argument: {key}")

    type_map: dict[str, type | tuple[type, ...]] = {
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
        "array": list,
        "object": dict,
    }

    for key, val in arguments.items():
        if key not in properties:
            continue
        prop = properties[key]
        expected_type = prop.get("type")
        if expected_type in type_map:
            py_type = type_map[expected_type]
            # bool is a subclass of int in Python, guard against it.
            if expected_type in ("integer", "number") and isinstance(val, bool):
                errors.append(f"Argument '{key}' must be of type {expected_type}")
            elif not isinstance(val, py_type):
                errors.append(f"Argument '{key}' must be of type {expected_type}")
                continue

        if "enum" in prop and val not in prop["enum"]:
            errors.append(f"Argument '{key}' must be one of {prop['enum']}")

        if isinstance(val, str):
            max_len = prop.get("maxLength")
            if max_len is not None and len(val) > max_len:
                errors.append(f"Argument '{key}' exceeds maxLength {max_len}")
            min_len = prop.get("minLength")
            if min_len is not None and len(val) < min_len:
                errors.append(f"Argument '{key}' shorter than minLength {min_len}")

    return errors


class ToolPolicyEngine:
    """Enforces allowlist, schema validation, prompt-injection scanning, and HITL approvals."""

    def __init__(
        self,
        scanner: PromptInjectionScanner | None = None,
        approval_store: ApprovalTokenStore | None = None,
        allowlist: set[str] | None = None,
    ) -> None:
        self.scanner = scanner or PromptInjectionScanner()
        self.approval_store = approval_store or ApprovalTokenStore(
            secret="tracegraph-local-dev-secret"
        )
        self._allowlist = set(allowlist) if allowlist is not None else None

    def is_allowed(self, tool_name: str) -> bool:
        if self._allowlist is None:
            return True
        return tool_name in self._allowlist

    def allow_tool(self, tool_name: str) -> None:
        if self._allowlist is None:
            self._allowlist = set()
        self._allowlist.add(tool_name)

    def authorize_call(
        self,
        tool: ToolDefinition | None,
        tool_name: str,
        arguments: dict[str, Any],
        approval_token: str | None = None,
        run_id: str | None = None,
    ) -> None:
        if tool is None or not self.is_allowed(tool_name):
            raise PolicyViolationError(
                f"Tool '{tool_name}' is not in the active allowlist.",
                code=-32001,
                data={"tool": tool_name, "reason": "not_allowed"},
            )

        schema_errors = validate_arguments_against_schema(arguments, tool.input_schema)
        if schema_errors:
            raise PolicyViolationError(
                f"Invalid arguments for tool '{tool_name}': {'; '.join(schema_errors)}",
                code=-32602,
                data={"tool": tool_name, "errors": schema_errors},
            )

        scan = self.scanner.scan_object(arguments)
        if not scan.is_safe:
            raise PolicyViolationError(
                f"Prompt injection detected in arguments for tool '{tool_name}'.",
                code=-32003,
                data={
                    "tool": tool_name,
                    "risk_score": scan.risk_score,
                    "matched_rules": scan.matched_rules,
                },
            )

        if tool.access_level == ToolAccessLevel.WRITE:
            ok, reason = self.approval_store.verify_and_consume(
                token=approval_token,
                tool_name=tool_name,
                arguments=arguments,
                run_id=run_id,
            )
            if not ok:
                raise PolicyViolationError(
                    reason,
                    code=-32002,
                    data={"tool": tool_name, "access_level": "write", "requires_approval": True},
                )
