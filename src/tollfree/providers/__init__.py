"""The interface the api layer calls. One implementation per CLI arrives in later build steps."""

from __future__ import annotations

from typing import Protocol

from tollfree.api import Request, Result


class Provider(Protocol):
    binary: str  # the CLI's name on PATH

    async def run(self, request: Request) -> Result:
        """Serve one request, or raise TollfreeError. Cancellation means the caller went away."""
        ...

    def unavailable_reason(self) -> str | None:
        """None when the provider can take requests now; otherwise why not (for GET /v1/models)."""
        ...

    def login_state(self) -> str:
        """subscription | api_key | logged_out | unknown, from the CLI's own status command (for GET /health)."""
        ...

    def version(self) -> str | None:
        """The CLI's `--version` output, or None if it gave none (for GET /health)."""
        ...
