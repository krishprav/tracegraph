"""Backward-compatible re-exports for MCP guardrails, approval tokens, and tool policy."""

from __future__ import annotations

from tracegraph.mcp.approval import ApprovalTokenStore, canonical_args_hash
from tracegraph.mcp.guardrails import (
    DEFAULT_INJECTION_RULES,
    InjectionRule,
    PromptInjectionScanner,
    ScanResult,
)
from tracegraph.mcp.policy import (
    PolicyViolationError,
    ToolAccessLevel,
    ToolDefinition,
    ToolPolicyEngine,
    validate_arguments_against_schema,
)

__all__ = [
    "ApprovalTokenStore",
    "DEFAULT_INJECTION_RULES",
    "InjectionRule",
    "PolicyViolationError",
    "PromptInjectionScanner",
    "ScanResult",
    "ToolAccessLevel",
    "ToolDefinition",
    "ToolPolicyEngine",
    "canonical_args_hash",
    "validate_arguments_against_schema",
]
