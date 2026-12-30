"""Single-use HMAC-signed HITL approval token store with injectable clock."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from collections.abc import Callable
from typing import Any


def canonical_args_hash(arguments: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest of JSON-serializable tool arguments."""
    encoded = json.dumps(arguments, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ApprovalTokenStore:
    """Issues and verifies single-use HMAC-signed HITL approval tokens bound to tool + args."""

    def __init__(
        self,
        secret: str,
        ttl_seconds: int = 900,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._secret = secret.encode("utf-8")
        self._ttl_seconds = ttl_seconds
        self._clock = clock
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
        expires_at = self._clock() + self._ttl_seconds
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
        if self._clock() > float(record["expires_at"]):
            return False, "HITL approval token has expired."
        if record["tool_name"] != tool_name:
            return False, "HITL approval token is bound to a different tool."
        if run_id is not None and record["run_id"] != run_id:
            return False, "HITL approval token is bound to a different run."
        if record["args_hash"] != canonical_args_hash(arguments):
            return False, "HITL approval token arguments do not match approved payload."

        record["used"] = True
        return True, "ok"
