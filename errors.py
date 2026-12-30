"""Vibe's failures, and what Hermes should do about each. Standard library only.

Vibe answers a failed turn with its own JSON-RPC codes (``vibe/acp/exceptions.py``). Hermes would read all of
them as "unknown" and retry, so a spent allowance was tried three times and never reached the fallback model.
"""

from __future__ import annotations

import re
from typing import Any

AUTH_REQUIRED = -32000
IMAGES_NOT_SUPPORTED = -31008
_REASONS = {
    AUTH_REQUIRED: "auth",
    -31001: "rate_limit",  # "billing" when its data says usage_limit
    -31002: "auth_permanent",  # a refused configuration: Mistral's 403 arrives as this one
    -31004: "context_overflow",
    -31005: "content_policy_blocked",
    -31006: "context_overflow",
    -31007: "image_corrupt",
    -31009: "auth",
    -31012: "model_entitlement",
}
_STATUS = re.compile(r"\bStatus (\d{3})\b")
_STATUS_REASONS = {401: "auth", 402: "billing", 403: "auth_permanent", 404: "model_not_found", 413: "payload_too_large",
                   429: "rate_limit", 503: "overloaded", 529: "overloaded"}
#: Vibe tries to shorten a prompt that is too long, and reports that attempt instead of the cause.
_TOO_LONG = ("compaction summary", "maximum context length", "context too long")
_RETRYABLE = {"rate_limit", "server_error", "overloaded", "timeout", "context_overflow", "payload_too_large",
              "image_corrupt"}
CANCELLED = "The Vibe call was stopped."


class VibeError(RuntimeError):
    """A failed Vibe call; ``reason`` is the Hermes failover reason, or None when it is not known."""

    def __init__(self, message: str, *, code: Any = None, data: Any = None, reason: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data if isinstance(data, dict) else {}
        self.reason = reason or _reason(code, message, self.data)


def _reason(code: Any, message: str, data: dict[str, Any]) -> str | None:
    if data.get("reason") == "usage_limit":
        return "billing"
    if reason := _REASONS.get(code):
        return reason
    if any(marker in message.lower() for marker in _TOO_LONG):
        return "context_overflow"
    if match := _STATUS.search(message):
        status = int(match[1])
        return _STATUS_REASONS.get(status) or ("server_error" if status >= 500 else "format_error")
    return None


def classify_api_error(error: Any, **_: Any) -> dict[str, Any] | None:
    """Hermes' ``ProviderProfile.classify_api_error`` hook; None leaves the verdict to Hermes."""
    # By name: Hermes can load this file as two different modules.
    reason = getattr(error, "reason", None) if type(error).__name__ == "VibeError" else None
    if not reason:
        return None
    verdict: dict[str, Any] = {"reason": reason, "retryable": reason in _RETRYABLE}
    if reason in ("context_overflow", "payload_too_large"):
        verdict["should_compress"] = True
    elif reason != "image_corrupt":
        verdict["should_fallback"] = True
    if not verdict["retryable"]:
        verdict["error_context"] = {"display_message": str(error)}
    return verdict
