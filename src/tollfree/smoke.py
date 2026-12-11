"""Live smoke test against a running tollfree.

    python -m tollfree.smoke --config <path> --model claude/haiku-5-5 --model codex/gpt-5.6-luna

Reads the base URL and API key from the same config file the service uses, then for each
model sends a tiny text request, a one-image request, a JSON-schema request and a
max_tokens 5 request on the Anthropic shape, plus a text request on the OpenAI shape.
Prints one PASS or FAIL line per check, sends a Pushover notification if anything failed,
and exits 0 only when every check passed. It uses a little quota per run.

Prompt and reply text never appear in the output or the notification.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from jsonschema import validators

from tollfree import notify
from tollfree.config import Config, load_config, read_api_key
from tollfree.models import ConfigError, ModelEntry

# A 64x64 solid red JPEG (861 bytes), the image the step 4 live smoke used.
RED_JPEG_B64 = (
    "/9j/4AAQSkZJRgABAQAASABIAAD/4QBMRXhpZgAATU0AKgAAAAgAAYdpAAQAAAABAAAAGgAAAAAAA6ABAAMAAAABAAEAAKACAAQA"
    "AAABAAAAQKADAAQAAAABAAAAQAAAAAD/7QA4UGhvdG9zaG9wIDMuMAA4QklNBAQAAAAAAAA4QklNBCUAAAAAABDUHYzZjwCyBOmA"
    "CZjs+EJ+/8AAEQgAQABAAwEiAAIRAQMRAf/EAB8AAAEFAQEBAQEBAAAAAAAAAAABAgMEBQYHCAkKC//EALUQAAIBAwMCBAMFBQQE"
    "AAABfQECAwAEEQUSITFBBhNRYQcicRQygZGhCCNCscEVUtHwJDNicoIJChYXGBkaJSYnKCkqNDU2Nzg5OkNERUZHSElKU1RVVldY"
    "WVpjZGVmZ2hpanN0dXZ3eHl6g4SFhoeIiYqSk5SVlpeYmZqio6Slpqeoqaqys7S1tre4ubrCw8TFxsfIycrS09TV1tfY2drh4uPk"
    "5ebn6Onq8fLz9PX29/j5+v/EAB8BAAMBAQEBAQEBAQEAAAAAAAABAgMEBQYHCAkKC//EALURAAIBAgQEAwQHBQQEAAECdwABAgMR"
    "BAUhMQYSQVEHYXETIjKBCBRCkaGxwQkjM1LwFWJy0QoWJDThJfEXGBkaJicoKSo1Njc4OTpDREVGR0hJSlNUVVZXWFlaY2RlZmdo"
    "aWpzdHV2d3h5eoKDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uLj5OXm5+jp6vLz"
    "9PX29/j5+v/bAEMAAgICAgICAwICAwUDAwMFBgUFBQUGCAYGBgYGCAoICAgICAgKCgoKCgoKCgwMDAwMDA4ODg4ODw8PDw8PDw8P"
    "D//bAEMBAgICBAQEBwQEBxALCQsQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEP/dAAQA"
    "BP/aAAwDAQACEQMRAD8A+P6KKK/nc/2QCiiigAooooAKKKKAP//Q+P6KKK/nc/2QCiiigAooooAKKKKAP//R+P6KKK/nc/2QCiii"
    "gAooooAKKKKAP//S+P6KKK/nc/2QCiiigAooooAKKKKAP//Z"
)
SCHEMA = {
    "type": "object",
    "properties": {"mammal": {"type": "boolean"}},
    "required": ["mammal"],
    "additionalProperties": False,
}
# Room for the reply plus Claude's minimum thinking; the replies themselves are a word or two.
REPLY_BUDGET = 300
# Added to the model's run deadline and queue wait, so tollfree times out before the smoke runner does.
HTTP_MARGIN_S = 30.0


@dataclass(frozen=True)
class Check:
    model: str
    name: str
    ok: bool
    reason: str  # short and safe for the notification: no prompt or reply text
    detail: str = ""  # stdout only, for example tollfree's error message

    def line(self) -> str:
        detail = f" - {self.detail}" if self.detail else ""
        return f"{'PASS' if self.ok else 'FAIL'} {self.model} {self.name}: {self.reason}{detail}"


@dataclass
class Reply:
    status: int  # 0 when no HTTP response arrived
    headers: dict[str, str]
    body: Any
    error: str = ""  # connection-level failure


class Smoke:
    def __init__(self, config: Config, api_key: str):
        host = f"[{config.host}]" if ":" in config.host else config.host
        self.base = f"http://{host}:{config.port}"
        self.config = config
        self.api_key = api_key

    def request(self, method: str, path: str, body: dict | None, timeout_s: float) -> Reply:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method, headers={
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        })
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return Reply(resp.status, _lower(resp.headers), _json(resp.read()))
        except urllib.error.HTTPError as exc:
            return Reply(exc.code, _lower(exc.headers), _json(exc.read()))
        except (urllib.error.URLError, OSError) as exc:
            return Reply(0, {}, None, error=str(getattr(exc, "reason", exc)))

    def preflight(self, model_ids: list[str]) -> tuple[list[Check], list[ModelEntry]]:
        """Check tollfree answers and each model is registered and available. Returns failures and models to test."""
        reply = self.request("GET", "/v1/models", None, 10.0)
        if reply.status != 200:
            reason, detail = _http_failure(reply)
            return [Check("tollfree", "reachable", False, reason, detail)], []
        listed = {m.get("id"): m for m in (reply.body or {}).get("data", []) if isinstance(m, dict)}
        failures, models = [], []
        for model_id in model_ids:
            entry = self.config.models.get(model_id)
            info = listed.get(model_id)
            if entry is None or info is None:
                failures.append(Check(model_id, "available", False, "not in the model registry"))
            elif not info.get("available"):
                failures.append(Check(model_id, "available", False, "unavailable", str(info.get("unavailable_reason"))))
            else:
                models.append(entry)
        return failures, models

    def run_checks(self, model: ModelEntry, report: Callable[[Check], None]) -> list[Check]:
        timeout_s = model.timeout_s + self.config.providers[model.provider].queue_timeout_s + HTTP_MARGIN_S
        results = []
        for name, path, body, verify in _checks(model):
            started = time.monotonic()
            reply = self.request("POST", path, body, timeout_s)
            elapsed = f"{time.monotonic() - started:.1f} s"
            if reply.status != 200:
                reason, detail = _http_failure(reply)
                check = Check(model.id, name, False, reason, detail)
            else:
                problem, passed = verify(model, reply)
                if problem is None:
                    problem = _upstream_problem(model, name, reply)
                check = Check(model.id, name, problem is None, problem or passed, elapsed)
            report(check)
            results.append(check)
        return results


def _anthropic(model: ModelEntry, content: Any, max_tokens: int = REPLY_BUDGET, **extra: Any) -> dict:
    return {"model": model.id, "max_tokens": max_tokens, "messages": [{"role": "user", "content": content}], **extra}


def _checks(model: ModelEntry):
    image = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": RED_JPEG_B64}},
        {"type": "text", "text": "What single color fills this image? One word."},
    ]
    json_format = {"format": {"type": "json_schema", "schema": SCHEMA}}
    return [
        ("text", "/v1/messages", _anthropic(model, "Reply with exactly: pong"), _verify_text),
        ("image", "/v1/messages", _anthropic(model, image), _verify_text),
        ("json_schema", "/v1/messages", _anthropic(model, "Is a cat a mammal?", output_config=json_format), _verify_json),
        ("max_tokens", "/v1/messages", _anthropic(model, "Count from 1 to 200, separated by spaces.", 5),
         _verify_max_tokens),
        ("openai_text", "/v1/chat/completions", {
            "model": model.id, "max_tokens": REPLY_BUDGET,
            "messages": [{"role": "user", "content": "Reply with exactly: pong"}],
        }, _verify_openai),
    ]


# Each verifier returns (failure reason or None, pass reason). Reasons never quote the reply.


def _anthropic_text(reply: Reply) -> tuple[str | None, str]:
    body = reply.body if isinstance(reply.body, dict) else {}
    stop = body.get("stop_reason")
    text = "".join(b.get("text", "") for b in body.get("content") or [] if isinstance(b, dict))
    if stop != "end_turn":
        return f"stop_reason {stop}, expected end_turn", ""
    if not text.strip():
        return "empty reply", ""
    return None, text


def _verify_text(model: ModelEntry, reply: Reply) -> tuple[str | None, str]:
    problem, _ = _anthropic_text(reply)
    return problem, "end_turn with a reply"


def _verify_json(model: ModelEntry, reply: Reply) -> tuple[str | None, str]:
    problem, text = _anthropic_text(reply)
    if problem:
        return problem, ""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return "reply is not valid JSON", ""
    error = next(iter(validators.validator_for(SCHEMA)(SCHEMA).iter_errors(value)), None)
    if error is not None:
        path = "/".join(str(p) for p in error.absolute_path) or "(root)"
        return f"reply does not match the schema at {path}", ""
    return None, "reply matches the schema"


def _verify_max_tokens(model: ModelEntry, reply: Reply) -> tuple[str | None, str]:
    if model.provider == "claude":
        stop = (reply.body or {}).get("stop_reason") if isinstance(reply.body, dict) else None
        if stop != "max_tokens":
            return f"stop_reason {stop}, expected max_tokens", ""
        return None, "stop_reason max_tokens"
    ignored = [name.strip() for name in reply.headers.get("tollfree-ignored", "").split(",")]
    if "max_tokens" not in ignored:
        return "tollfree-ignored header does not list max_tokens", ""
    return None, "tollfree-ignored lists max_tokens"


def _verify_openai(model: ModelEntry, reply: Reply) -> tuple[str | None, str]:
    try:
        choice = reply.body["choices"][0]
        finish, content = choice.get("finish_reason"), choice["message"].get("content")
    except (TypeError, KeyError, IndexError, AttributeError):
        return "response has no choices[0].message", ""
    if finish != "stop":
        return f"finish_reason {finish}, expected stop", ""
    if not isinstance(content, str) or not content.strip():
        return "empty reply", ""
    return None, "finish_reason stop with a reply"


def _upstream_problem(model: ModelEntry, check: str, reply: Reply) -> str | None:
    """Claude must make exactly one upstream request, or at most 2 on the truncated max_tokens call
    and on the json_schema call (the CLI nudges a reply written as text). Other providers cannot count theirs."""
    if model.provider != "claude":
        return None
    value = reply.headers.get("tollfree-upstream-requests", "")
    if not value.isdigit():
        return "no tollfree-upstream-requests header"
    limit = 2 if check in ("max_tokens", "json_schema") else 1
    if not 1 <= int(value) <= limit:
        return f"{value} upstream requests, expected {'at most 2' if limit == 2 else 'exactly 1'}"
    return None


def _http_failure(reply: Reply) -> tuple[str, str]:
    """(safe reason, detail) for a non-200 reply. The reason is the status and tollfree's error type."""
    if reply.status == 0:
        return "no response from tollfree", reply.error
    error = reply.body.get("error") if isinstance(reply.body, dict) else None
    if isinstance(error, dict):
        return f"HTTP {reply.status} {error.get('type')}", str(error.get("message", ""))[:300]
    return f"HTTP {reply.status}", ""


def _lower(headers) -> dict[str, str]:
    return {k.lower(): v for k, v in headers.items()} if headers else {}


def _json(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None


def run(config: Config, api_key: str, model_ids: list[str], report: Callable[[Check], None]) -> list[Check]:
    smoke = Smoke(config, api_key)
    results, models = smoke.preflight(model_ids)
    for check in results:
        report(check)
    for model in models:
        results += smoke.run_checks(model, report)
    return results


def summary(failed: list[Check]) -> str:
    return "\n".join(f"{c.model} {c.name}: {c.reason}" for c in failed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tollfree.smoke", description="Live smoke test of a running tollfree.")
    parser.add_argument("--config", required=True, help="the YAML config file the service runs with")
    parser.add_argument("--model", action="append", required=True, dest="models",
                        help="prefixed model id to test, for example claude/haiku-5-5; repeat once per provider")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(levelname)s %(name)s %(message)s")

    def report(check: Check) -> None:
        print(check.line(), flush=True)

    try:
        config = load_config(args.config)
        api_key = read_api_key(config.api_key_file)
    except ConfigError as exc:
        failed = [Check("tollfree", "config", False, "cannot load the config", str(exc))]
        report(failed[0])
    else:
        failed = [c for c in run(config, api_key, args.models, report) if not c.ok]
    if not failed:
        return 0
    print(f"smoke: {len(failed)} check(s) failed", flush=True)
    notify.send_failure(summary(failed))
    return 1


if __name__ == "__main__":
    sys.exit(main())
