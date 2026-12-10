"""TollfreeError and the error table."""

from __future__ import annotations

from typing import Any

# type -> (HTTP status, client should retry)
ERRORS: dict[str, tuple[int, bool]] = {
    "unauthorized": (401, False),
    "unsupported": (400, False),
    "plan_limit": (429, False),
    "usage_reserve": (429, False),
    "billing": (402, False),
    "logged_out": (401, False),
    "provider_missing": (503, False),
    "busy": (503, True),
    "upstream_unavailable": (503, True),
    "provider_error": (502, False),
    "model_mismatch": (502, False),
    "schema_mismatch": (502, False),
    "timeout": (504, False),
}


class TollfreeError(Exception):
    """A failure with its own status and type. `extra` goes into the error body; `field` names the bad field."""

    def __init__(
        self,
        type: str,
        message: str,
        *,
        field: str | None = None,
        retry_after_s: int | None = None,
        extra: dict[str, Any] | None = None,
    ):
        if type not in ERRORS:
            raise ValueError(f"unknown error type {type!r}")
        super().__init__(message)
        self.type = type
        self.message = message
        self.field = field
        self.retry_after_s = retry_after_s
        self.extra = extra or {}

    @property
    def status(self) -> int:
        return ERRORS[self.type][0]

    @property
    def should_retry(self) -> bool:
        return ERRORS[self.type][1]
