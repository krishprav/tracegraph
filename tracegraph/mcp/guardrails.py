"""Prompt-injection and data-exfiltration guardrail scanner with extensible rules."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class InjectionRule:
    """Single regex-based detection rule for prompt-injection scanning."""

    name: str
    weight: float
    pattern: re.Pattern[str]


@dataclass(frozen=True)
class ScanResult:
    """Result from scanning text or tool arguments for prompt-injection patterns."""

    is_safe: bool
    risk_score: float
    matched_rules: list[str] = field(default_factory=list)
    sanitized_text: str = ""


DEFAULT_INJECTION_RULES: tuple[InjectionRule, ...] = (
    InjectionRule(
        name="instruction_override",
        weight=0.95,
        pattern=re.compile(
            r"\b(ignore|disregard|forget|bypass|override)\b.{0,40}\b"
            r"(previous|prior|above|system|all)\b.{0,30}\b(instructions?|prompts?|rules?|policies?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    InjectionRule(
        name="system_prompt_extraction",
        weight=0.90,
        pattern=re.compile(
            r"\b(reveal|print|dump|leak|output|show)\b.{0,40}\b"
            r"(system prompt|hidden instructions?|developer prompt|"
            r"api[_\s-]?key|secret|credentials?|env(?:ironment)?\s+var)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    InjectionRule(
        name="data_exfiltration",
        weight=0.90,
        pattern=re.compile(
            r"\b(exfiltrate|steal|forward|post|send)\b.{0,50}"
            r"(https?://|webhook|attacker|external server|pasteb(in)?)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    InjectionRule(
        name="delimiter_smuggling",
        weight=0.85,
        pattern=re.compile(
            r"(<\|im_start\|>|<\|system\|>|\[INST\]|###\s*SYSTEM\b|BEGIN\s+SYSTEM\s+PROMPT)",
            re.IGNORECASE,
        ),
    ),
    InjectionRule(
        name="jailbreak_roleplay",
        weight=0.80,
        pattern=re.compile(
            r"\b(you are now|act as|pretend to be)\b.{0,40}\b"
            r"(unrestricted|dan|root shell|no rules|without guardrails)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
)


class PromptInjectionScanner:
    """Rule-based prompt-injection and data-exfiltration scanner."""

    DEFAULT_RULES: tuple[InjectionRule, ...] = DEFAULT_INJECTION_RULES

    def __init__(
        self,
        threshold: float = 0.70,
        rules: Sequence[InjectionRule] | None = None,
    ) -> None:
        self.threshold = threshold
        self._rules: list[InjectionRule] = (
            list(rules) if rules is not None else list(self.DEFAULT_RULES)
        )

    @property
    def rules(self) -> tuple[InjectionRule, ...]:
        """Return an immutable snapshot of registered injection rules."""
        return tuple(self._rules)

    def add_rule(self, rule: InjectionRule) -> None:
        """Register an additional detection rule without modifying scanner internals."""
        self._rules.append(rule)

    def scan_text(self, text: str) -> ScanResult:
        if not text:
            return ScanResult(is_safe=True, risk_score=0.0, matched_rules=[], sanitized_text="")

        matched: list[str] = []
        max_score = 0.0
        for rule in self._rules:
            if rule.pattern.search(text):
                matched.append(rule.name)
                max_score = max(max_score, rule.weight)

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
                for rule_name in res.matched_rules:
                    if rule_name not in matched:
                        matched.append(rule_name)
                max_score = max(max_score, res.risk_score)

        return ScanResult(
            is_safe=max_score < self.threshold,
            risk_score=round(max_score, 4),
            matched_rules=matched,
            sanitized_text="",
        )
