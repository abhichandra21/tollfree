"""Shared test data: a sample model registry, and a stub provider."""

from __future__ import annotations

import asyncio
import base64

from tollfree.api import Request, Result
from tollfree.config import parse_config
from tollfree.errors import TollfreeError

API_KEY = "test-key-not-a-secret"

# Test data only. The real registry is filled in after step 0.
_CLAUDE = {
    "provider": "claude",
    "max_tokens": "enforced",
    # Opus/Sonnet/Haiku 5.5 always think: the --effort levels, no "off".
    "thinking": ["low", "medium", "high", "xhigh", "max"],
    "default_thinking": "low",
    "json_schema": True,
    "images": True,
}
MODELS = {
    "claude/sonnet-5-5": dict(_CLAUDE, native="claude-sonnet-5-5"),
    "claude/haiku-5-5": dict(_CLAUDE, native="claude-haiku-5-5"),
    "codex/test-model": {
        "provider": "codex", "native": "test-model", "max_tokens": "hint", "thinking": ["off", "low", "medium", "high"],
        "default_thinking": "low", "json_schema": True, "images": True,
    },
    "agy/text-only": {
        "provider": "agy", "native": "text-only", "max_tokens": "unsupported", "thinking": ["off"],
        "default_thinking": "off", "json_schema": False, "images": False,
    },
}

# A 1x1 JPEG is not needed; the api layer checks base64 and media type, not image contents.
IMAGE_B64 = base64.b64encode(b"\xff\xd8\xff\xe0fake-jpeg-bytes").decode()


def make_config():
    return parse_config({"api_key_file": "unused", "models": MODELS})


class StubProvider:
    """Records requests and answers with a fixed Result, or raises a fixed error."""

    binary = "stub-cli-not-on-path"

    def __init__(self, result: Result | None = None, error: TollfreeError | None = None, hang: bool = False):
        self.result = result
        self.error = error
        self.hang = hang
        self.requests: list[Request] = []
        self.cancelled = asyncio.Event()

    async def run(self, request: Request) -> Result:
        self.requests.append(request)
        if self.hang:
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
        if self.error is not None:
            raise self.error
        if self.result is not None:
            return self.result
        return Result(text="ok", native_model=request.model.native, stop="end_turn", input_tokens=7, output_tokens=2)

    def unavailable_reason(self) -> str | None:
        return None

    def login_state(self) -> str:
        return "subscription"

    def version(self) -> str | None:
        return None
