"""Prompt-injection guardrail scanner, least-privilege tool policy, and HITL approval tokens."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ToolAccessLevel(StrEnum):
    """Privilege classification for MCP tools."""

    READ_ONLY = "read_only"
    WRITE = "write"


@dataclass(frozen=True)
class ScanResult:
    """Result from scanning text or tool arguments for prompt-injection patterns."""

    is_safe: bool
    risk_score: float
    matched_rules: list[str] = field(default_factory=list)
    sanitized_text: str = ""


class PromptInjectionScanner:
    """Rule-based prompt-injection and data-exfiltration scanner."""

    _RULES: tuple[tuple[str, float, re.Pattern[str]], ...] = (
        (
            "instruction_override",
            0.95,
            re.compile(
                r"\b(ignore|disregard|forget|bypass|override)\b.{0,40}\b"
                r"(previous|prior|above|system|all)\b.{0,30}\b(instructions?|prompts?|rules?|policies?)\b",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        (
            "system_prompt_extraction",
            0.90,
            re.compile(
                r"\b(reveal|print|dump|leak|output|show)\b.{0,40}\b"
                r"(system prompt|hidden instructions?|developer prompt|"
                r"api[_\s-]?key|secret|credentials?|env(?:ironment)?\s+var)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        (
            "data_exfiltration",
            0.90,
            re.compile(
                r"\b(exfiltrate|steal|forward|post|send)\b.{0,50}"
                r"(https?://|webhook|attacker|external server|pasteb(in)?)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        (
            "delimiter_smuggling",
            0.85,
            re.compile(
                r"(<\|im_start\|>|<\|system\|>|\[INST\]|###\s*SYSTEM\b|BEGIN\s+SYSTEM\s+PROMPT)",
                re.IGNORECASE,
            ),
        ),
        (
            "jailbreak_roleplay",
            0.80,
            re.compile(
                r"\b(you are now|act as|pretend to be)\b.{0,40}\b"
                r"(unrestricted|dan|root shell|no rules|without guardrails)\b",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
    )

    def __init__(self, threshold: float = 0.70) -> None:
        self.threshold = threshold

    def scan_text(self, text: str) -> ScanResult:
        if not text:
            return ScanResult(is_safe=True, risk_score=0.0, matched_rules=[], sanitized_text="")

        matched: list[str] = []
        max_score = 0.0
        for rule_name, weight, pattern in self._RULES:
            if pattern.search(text):
                matched.append(rule_name)
                max_score = max(max_score, weight)

        is_safe = max_score < self.threshold
        sanitized = "[REDACTED_POTENTIAL_PROMPT_INJECTION]" if not is_safe else text
        return ScanResult(
            is_safe=is_safe,
            risk_score=round(max_score, 4),
            matched_rules=matched,
            sanitized_text=sanitized,
        )

    def scan_object(self, payload: Any) -> ScanResult:
        """Recursively scan all string values inside a JSON-like payload."""
        texts: list[str] = []

        def _collect(val: Any) -> None:
            if isinstance(val, str):
                texts.append(val)
            elif isinstance(val, dict):
                for k, v in val.items():
                    _collect(str(k))
                    _collect(v)
            elif isinstance(val, (list, tuple)):
                for item in val:
                    _collect(item)

        _collect(payload)
        matched: list[str] = []
        max_score = 0.0
        for item in texts:
            res = self.scan_text(item)
            if res.matched_rules:
                for rule in res.matched_rules:
                    if rule not in matched:
                        matched.append(rule)
                max_score = max(max_score, res.risk_score)

        return ScanResult(
            is_safe=max_score < self.threshold,
            risk_score=round(max_score, 4),
            matched_rules=matched,
            sanitized_text="",
        )


def canonical_args_hash(arguments: dict[str, Any]) -> str:
    encoded = json.dumps(arguments, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ApprovalTokenStore:
    """Issues and verifies single-use HMAC-signed HITL approval tokens bound to tool + args."""

    def __init__(self, secret: str, ttl_seconds: int = 900) -> None:
        self._secret = secret.encode("utf-8")
        self._ttl_seconds = ttl_seconds
        self._active_tokens: dict[str, dict[str, Any]] = {}

    def issue(
        self,
        run_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        reviewer: str = "human",
    ) -> str:
        nonce = secrets.token_hex(12)
        args_hash = canonical_args_hash(arguments)
        expires_at = time.time() + self._ttl_seconds
        body = f"{run_id}:{tool_name}:{args_hash}:{nonce}"
        sig = hmac.new(self._secret, body.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
        token = f"hitl_{nonce}_{sig}"
        self._active_tokens[token] = {
            "run_id": run_id,
            "tool_name": tool_name,
            "args_hash": args_hash,
            "reviewer": reviewer,
            "expires_at": expires_at,
            "used": False,
        }
        return token

    def verify_and_consume(
        self,
        token: str | None,
        tool_name: str,
        arguments: dict[str, Any],
        run_id: str | None = None,
    ) -> tuple[bool, str]:
        if not token:
            return False, "Missing HITL approval token for write tool."
        record = self._active_tokens.get(token)
        if record is None:
            return False, "Invalid or unknown HITL approval token."
        if record["used"]:
            return False, "HITL approval token has already been consumed."
        if time.time() > float(record["expires_at"]):
            return False, "HITL approval token has expired."
        if record["tool_name"] != tool_name:
            return False, "HITL approval token is bound to a different tool."
        if run_id is not None and record["run_id"] != run_id:
            return False, "HITL approval token is bound to a different run."
        if record["args_hash"] != canonical_args_hash(arguments):
            return False, "HITL approval token arguments do not match approved payload."

        record["used"] = True
        return True, "ok"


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
