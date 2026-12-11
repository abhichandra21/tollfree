"""claude provider: one `claude -p` process per request.

Checked against Claude Code 2.1.335. Output is stream-json; see tests/fixtures/claude/2.1.335.
`claude auth status` prints JSON (its default); a claude.ai login shows authMethod "claude.ai" and
apiProvider "firstParty" (auth_status.stdout in the same folder).
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import re
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tollfree import process
from tollfree.api import ImagePart, Request, Result
from tollfree.errors import TollfreeError
from tollfree.guard import Guard, UsageReading, parse_claude_rate_limit

# When a reply hits CLAUDE_CODE_MAX_OUTPUT_TOKENS, the CLI injects this synthetic user message and
# calls the model again (no switch turns it off, and --max-turns does not stop it). tollfree kills
# the CLI on the first one and returns the first generation, which is the real max_tokens reply.
_RESUME_PREFIX = "Output token limit hit"
_STDERR_TAIL_LINES = 5
# One line per model request in the --debug-file log (checked on 2.1.335).
_API_REQUEST = re.compile(rb"\[API REQUEST\] /v1/messages")
# The guard scope: Claude has one quota group.
SCOPE = "claude"


class ClaudeProvider:
    def __init__(
        self, config_dir: Path, guard: Guard, *, binary: str = "claude",
        idle_timeout_s: float = process.DEFAULT_IDLE_TIMEOUT_S,
    ):
        """`guard` must already have the "claude" scope (see SCOPE)."""
        self.config_dir = config_dir
        self.guard = guard
        self.binary = binary
        self.idle_timeout_s = idle_timeout_s
        # Paid-usage guard: set once `claude auth status` has shown a claude.ai login in this process.
        self._subscription_seen = False

    def login_state(self) -> str:
        """subscription | api_key | logged_out | unknown, from `claude auth status` with tollfree's
        CLAUDE_CONFIG_DIR. api_key covers every login that is not claude.ai: API key, Bedrock, Vertex."""
        ran = process.run_status([self.binary, "auth", "status", "--json"], self.status_env())
        return parse_login_status(ran.stdout) if ran is not None else "unknown"

    def version(self) -> str | None:
        return process.version([self.binary, "--version"], self.status_env())

    def unavailable_reason(self) -> str | None:
        state = self.guard.snapshot("claude").get(SCOPE)
        if state and state["blocked"]:
            until = state["blocked_until"] or "an unknown reset time"
            return f"cut off ({state['status']}) until {until}"
        if shutil.which(self.binary) is None:
            return f"{self.binary} is not installed or not on PATH"
        login = self.login_state()
        if login == "subscription":
            return None
        if login == "api_key":
            return "claude is not logged in with a claude.ai subscription; run claude auth login --claudeai with tollfree's CLAUDE_CONFIG_DIR"
        if login == "unknown":
            return "claude auth status gave no readable answer"
        return "claude is not logged in; run claude auth login --claudeai with tollfree's CLAUDE_CONFIG_DIR"

    async def run(self, request: Request) -> Result:
        await self._require_subscription()
        # Raises 402 billing, 429 usage_reserve or 503 busy before anything is spawned.
        with self.guard.admit(SCOPE) as call:
            def on_line(line: bytes) -> bool:
                # Readings reach the guard as they arrive, so an overage reading still blocks
                # Claude when the call then times out or is cancelled.
                for reading in usage_readings(line, time.time()):
                    self.guard.record(SCOPE, reading)
                return is_resume_event(line)

            work = Path(tempfile.mkdtemp(prefix="tollfree-claude-"))  # mode 0700
            try:
                ran = await process.run(
                    self.argv(request, work),
                    stdin=stdin_message(request),
                    env=process.build_env(self.env(request)),
                    cwd=work,
                    timeout_s=request.model.timeout_s,
                    idle_timeout_s=self.idle_timeout_s,
                    stop_on_line=on_line,
                )
                upstream = count_upstream_requests(work / "debug.log")
            finally:
                shutil.rmtree(work, ignore_errors=True)
            # Readings first: an overage reading discards the reply (402), and a plan-limit
            # failure still stores its reading.
            for reading in usage_readings(ran.stdout, time.time()):
                call.record(reading)
        return dataclasses.replace(parse_output(ran), upstream_requests=upstream)

    async def _require_subscription(self) -> None:
        """Before the first model call, the login must be claude.ai, never an API key or a cloud
        provider. A good answer is kept for the process lifetime."""
        if self._subscription_seen:
            return
        if shutil.which(self.binary) is None:
            raise TollfreeError("provider_missing", f"{self.binary} is not installed or not on PATH")
        # In a thread: `claude auth status` is a blocking subprocess.
        login = await asyncio.to_thread(self.login_state)
        if login != "subscription":
            raise TollfreeError(
                "logged_out", f"claude login is {login}, not a claude.ai subscription; "
                "run claude auth login --claudeai with tollfree's CLAUDE_CONFIG_DIR",
                extra={"provider": "claude"},
            )
        self._subscription_seen = True

    def argv(self, request: Request, work: Path) -> list[str]:
        system_file = work / "system.txt"
        system_file.write_text(request.system or "")
        argv = [
            self.binary, "-p",
            "--output-format", "stream-json", "--verbose",
            "--input-format", "stream-json",
            "--model", request.model.native,
            "--max-turns", "1",
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "",
            "--system-prompt-file", str(system_file),
            "--no-session-persistence",
            "--debug-file", str(work / "debug.log"),  # to count upstream requests
        ]
        effort = request.effort
        if effort is None and request.model.default_thinking != "off":
            effort = request.model.default_thinking
        if effort is not None:
            argv += ["--effort", effort]
        if request.json_schema is not None:
            schema = json.dumps(request.json_schema)
            if len(schema.encode()) > process.MAX_ARG_BYTES:
                field = "response_format.json_schema.schema" if request.api == "openai" else "output_config.format.schema"
                raise TollfreeError(
                    "unsupported", f"{field}: too long for claude, which takes it as one argument of at most "
                    f"{process.MAX_ARG_BYTES} bytes", field=field,
                )
            # When the model writes the JSON as text instead of calling StructuredOutput, the CLI sends
            # a "[structured-output-enforce]" nudge that needs a second turn (seen on 2.1.345).
            argv[argv.index("--max-turns") + 1] = "2"
            argv += ["--json-schema", schema]
        return argv

    def status_env(self) -> dict[str, str]:
        """For `auth status` and `--version`: the same allowlisted environment a call gets."""
        return process.build_env({"CLAUDE_CONFIG_DIR": str(self.config_dir), "DISABLE_AUTOUPDATER": "1"})

    def env(self, request: Request) -> dict[str, str]:
        extra = {
            "CLAUDE_CONFIG_DIR": str(self.config_dir),
            "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
            "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
            "CLAUDE_CODE_DISABLE_FILE_MENTIONS": "1",
            "CLAUDE_CODE_MAX_RETRIES": "0",
            "DISABLE_AUTOUPDATER": "1",
        }
        if request.max_tokens is not None:
            extra["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(request.max_tokens)
        if request.thinking == "off":  # only for models whose registry entry can turn it off
            extra["MAX_THINKING_TOKENS"] = "0"
        return extra


def parse_login_status(status_stdout: bytes) -> str:
    """Read `claude auth status --json`. Only a logged-in claude.ai login on Anthropic's own API is a
    subscription; anything else logged in (API key, Bedrock, Vertex) counts as api_key."""
    try:
        status = json.loads(status_stdout)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return "unknown"
    if not isinstance(status, dict) or not isinstance(status.get("loggedIn"), bool):
        return "unknown"
    if not status["loggedIn"]:
        return "logged_out"
    if status.get("authMethod") == "claude.ai" and status.get("apiProvider") == "firstParty":
        return "subscription"
    return "api_key"


def stdin_message(request: Request) -> bytes:
    blocks: list[dict[str, Any]] = []
    for part in request.content:
        if isinstance(part, ImagePart):
            data = base64.b64encode(part.data).decode()
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": part.media_type, "data": data}})
        else:
            blocks.append({"type": "text", "text": part.text})
    message = {"type": "user", "message": {"role": "user", "content": blocks}}
    return (json.dumps(message) + "\n").encode()


def is_resume_event(line: bytes) -> bool:
    if b"isSynthetic" not in line:
        return False
    # Runs inside the stdout reader: anything that is not a resume event answers False, never raises.
    try:
        event = json.loads(line)
    except ValueError:
        return False
    if not isinstance(event, dict) or event.get("type") != "user" or not event.get("isSynthetic"):
        return False
    message = event.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, list):
        return False
    return any(isinstance(b, dict) and str(b.get("text", "")).startswith(_RESUME_PREFIX) for b in content)


def count_upstream_requests(debug_log: Path) -> int | None:
    """Model requests the CLI made, from its debug log; None if it wrote no log."""
    try:
        return len(_API_REQUEST.findall(debug_log.read_bytes()))
    except OSError:
        return None


def usage_readings(stdout: bytes, read_at: float) -> list[UsageReading]:
    """Every rate_limit_event in the output, as guard readings. Unparseable lines are skipped here;
    parse_output reports them."""
    readings = []
    for raw in stdout.splitlines():
        if b"rate_limit_event" not in raw:
            continue
        try:
            event = json.loads(raw)
        except ValueError:  # bad JSON or bad UTF-8; this runs inside the stdout reader, so never raise
            continue
        reading = parse_claude_rate_limit(event, read_at)
        if reading is not None:
            readings.append(reading)
    return readings


def parse_output(ran: process.ProcessResult) -> Result:
    events = []
    for raw in ran.stdout.splitlines():
        if not raw.strip():
            continue
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            raise _provider_error(ran, "claude printed output that is not stream-json") from None
        if not isinstance(event, dict):
            raise _provider_error(ran, "claude printed output that is not stream-json")
        events.append(event)

    first = _first_generation(events)
    if ran.stopped:
        if first is None:
            raise _provider_error(ran, "claude hit the output limit before any reply")
        text, model, usage = first
        return Result(text=text, native_model=model, stop="max_tokens", input_tokens=_input_tokens(usage), output_tokens=None)

    final = next((e for e in reversed(events) if e.get("type") == "result"), None)
    if final is None:
        raise _provider_error(ran, f"claude exited with code {ran.returncode} and no result")
    if final.get("is_error") or final.get("subtype") != "success":
        raise _result_error(final, events, ran)
    if first is None:
        raise _provider_error(ran, "claude returned a result with no assistant reply")
    text, model, _ = first

    stop = final.get("stop_reason")
    if final.get("structured_output") is not None:
        # --json-schema: the CLI delivers the reply through its own StructuredOutput tool.
        text, stop = json.dumps(final["structured_output"]), "end_turn"
    if stop not in ("end_turn", "max_tokens", "refusal"):
        raise _provider_error(ran, f"claude ended with unexpected stop_reason {stop!r}")
    usage = final.get("usage") or {}
    return Result(
        text=text, native_model=model, stop=stop,
        input_tokens=_input_tokens(usage), output_tokens=usage.get("output_tokens"),
    )


def _first_generation(events: list[dict]) -> tuple[str, str, dict] | None:
    """Text, model and usage of the first assistant message. Later ones are never returned."""
    message_id = None
    texts: list[str] = []
    model = usage = None
    for event in events:
        if event.get("type") != "assistant":
            continue
        message = event.get("message") or {}
        if message_id is None:
            message_id, model, usage = message.get("id"), message.get("model"), message.get("usage") or {}
        elif message.get("id") != message_id:
            break
        texts += [b.get("text", "") for b in message.get("content") or [] if b.get("type") == "text"]
    if message_id is None or not model:
        return None
    return "".join(texts), model, usage


def _input_tokens(usage: dict) -> int | None:
    if "input_tokens" not in usage:
        return None
    return sum(usage.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))


def _result_error(final: dict, events: list[dict], ran: process.ProcessResult) -> TollfreeError:
    status = final.get("api_error_status")
    message = str(final.get("result") or _reported(final))[:300]
    lowered = message.lower()
    if status in (401, 403) or "/login" in lowered or "not logged in" in lowered:
        return TollfreeError("logged_out", f"claude is not logged in: {message}", extra={"provider": "claude"})
    if status == 402 or (status == 400 and "extra usage" in lowered):
        return TollfreeError("billing", f"claude call would use paid usage: {message}")
    if status == 429:
        return _plan_limit(events, message)
    if isinstance(status, int) and (status >= 500 or status == 529):
        return TollfreeError("upstream_unavailable", f"Anthropic is unavailable: {message}", retry_after_s=30)
    return _provider_error(ran, message)


def _reported(final: dict) -> str:
    """For an error result with no result text: the fields that say what went wrong."""
    fields = [f"{key} {final[key]!r}" for key in ("subtype", "errors", "terminal_reason", "stop_reason") if final.get(key)]
    return "claude reported an error: " + ", ".join(fields) if fields else "claude reported an error"


def _plan_limit(events: list[dict], message: str) -> TollfreeError:
    info = next(
        (e.get("rate_limit_info") or {} for e in reversed(events) if e.get("type") == "rate_limit_event"), {}
    )
    resets_at = info.get("resetsAt")
    extra: dict[str, Any] = {"window": info.get("rateLimitType")}
    retry_after = None
    if isinstance(resets_at, (int, float)):
        extra["resets_at"] = datetime.fromtimestamp(resets_at, timezone.utc).isoformat()
        retry_after = max(0, int(resets_at - time.time()))
    return TollfreeError("plan_limit", f"Claude plan window used up: {message}", retry_after_s=retry_after, extra=extra)


def _provider_error(ran: process.ProcessResult, message: str) -> TollfreeError:
    tail = ran.stderr.decode(errors="replace").strip().splitlines()[-_STDERR_TAIL_LINES:]
    return TollfreeError("provider_error", message, extra={"stderr": "\n".join(tail)})
