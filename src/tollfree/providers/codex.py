"""codex provider: one `codex exec` process per request.

Checked against codex-cli 0.149.1. Output is --json events; see tests/fixtures/codex/0.149.1.
The events carry no model name and no rate-limit data, only token usage on turn.completed, so
there is no model_mismatch check (the requested model is reported as the one that served) and no
usage reading for the cutoff.

Codex retries failed connections itself (5 over WebSocket, then 5 over HTTPS). 0.149.1 has no way
to turn that off for its built-in provider: model_providers.openai.* is refused as a reserved id.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import tempfile
from pathlib import Path

from tollfree import process
from tollfree.api import ImagePart, Request, Result, TextPart
from tollfree.errors import TollfreeError

# Codex features that load account connectors, plugins, tools or sub-agents. None are needed to
# answer one prompt, and "apps" loads the ChatGPT account's connectors (one failed with an MCP
# auth error during step 0). Turning them off also cut the input from about 11k to 8.7k tokens.
DISABLED_FEATURES = (
    "apps", "plugins", "remote_plugin", "browser_use", "computer_use", "image_generation", "multi_agent",
    "goals", "hooks", "shell_tool", "unified_exec", "tool_suggest", "in_app_browser",
)
_IMAGE_SUFFIX = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "image/gif": "gif"}
_STDERR_TAIL_LINES = 5
# A failure codex reports in plain text, for example "unexpected status 401 Unauthorized: ..." or,
# once its own retries run out, "exceeded retry limit, last status: 429 Too Many Requests".
_PLAIN_STATUS = re.compile(r"\bstatus:? (\d{3})\b")


class CodexProvider:
    def __init__(self, codex_home: Path, *, binary: str = "codex", idle_timeout_s: float = process.DEFAULT_IDLE_TIMEOUT_S):
        self.codex_home = codex_home
        self.binary = binary
        self.idle_timeout_s = idle_timeout_s
        # Paid-usage guard: set once `codex login status` has said ChatGPT in this process.
        self._subscription_seen = False

    def login_state(self) -> str:
        """subscription | api_key | logged_out | unknown, from `codex login status` with tollfree's CODEX_HOME.
        Proves a token exists, not that it works."""
        ran = process.run_status([self.binary, "login", "status"], self.env())
        if ran is None:
            return "unknown"  # not installed, or no answer in time
        status = (ran.stdout + ran.stderr).decode(errors="replace").lower()
        if ran.returncode == 0 and "logged in using chatgpt" in status:
            return "subscription"
        if "api key" in status:
            return "api_key"
        return "logged_out"

    def version(self) -> str | None:
        return process.version([self.binary, "--version"], self.env())

    def unavailable_reason(self) -> str | None:
        """Binary on PATH and `codex login status` says ChatGPT."""
        if shutil.which(self.binary) is None:
            return f"{self.binary} is not installed or not on PATH"
        state = self.login_state()
        if state == "subscription":
            return None
        if state == "api_key":
            return "codex is logged in with an API key, not ChatGPT; run codex login with tollfree's CODEX_HOME"
        if state == "unknown":
            return f"codex login status did not answer within {process.STATUS_TIMEOUT_S} s"
        return "codex is not logged in; run codex login with tollfree's CODEX_HOME"

    async def run(self, request: Request) -> Result:
        await self._require_subscription()
        work = Path(tempfile.mkdtemp(prefix="tollfree-codex-"))  # mode 0700
        try:
            ran = await process.run(
                self.argv(request, work),
                stdin=prompt(request).encode(),
                env=self.env(),
                cwd=work,
                timeout_s=request.model.timeout_s,
                idle_timeout_s=self.idle_timeout_s,
            )
        finally:
            shutil.rmtree(work, ignore_errors=True)
        return parse_output(ran, request.model.native)

    async def _require_subscription(self) -> None:
        """Before the first model call, the login must be ChatGPT, never an API key. A good answer is kept."""
        if self._subscription_seen:
            return
        if shutil.which(self.binary) is None:
            raise TollfreeError("provider_missing", f"{self.binary} is not installed or not on PATH")
        # In a thread: `codex login status` is a blocking subprocess.
        reason = await asyncio.to_thread(self.unavailable_reason)
        if reason is not None:
            raise TollfreeError("logged_out", reason, extra={"provider": "codex"})
        self._subscription_seen = True

    def argv(self, request: Request, work: Path) -> list[str]:
        """The command line. Writes the images and the schema into `work`; the prompt goes on stdin."""
        argv = [
            self.binary, "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox", "read-only",
            "--ignore-user-config",  # no $CODEX_HOME/config.toml, even if one appears later
            "--ignore-rules",  # no execpolicy .rules files
            "--cd", str(work),
            "--model", request.model.native,
        ]
        for feature in DISABLED_FEATURES:
            argv += ["--disable", feature]
        if request.system:
            # Measured once escaped: each control character grows to 6 bytes.
            setting = f"developer_instructions={toml_string(request.system)}"
            if len(setting.encode()) > process.MAX_ARG_BYTES:
                raise TollfreeError(
                    "unsupported", f"system: too long for codex, which takes it as one argument of at most "
                    f"{process.MAX_ARG_BYTES} bytes once escaped", field="system",
                )
            argv += ["-c", setting]
        effort = request.effort
        if effort is None and request.model.default_thinking != "off":
            effort = request.model.default_thinking
        if effort is not None:
            argv += ["-c", f"model_reasoning_effort={toml_string(effort)}"]
        images = [part for part in request.content if isinstance(part, ImagePart)]
        for number, image in enumerate(images, start=1):
            path = work / f"img_{number:02d}.{_IMAGE_SUFFIX[image.media_type]}"
            path.write_bytes(image.data)
            argv += ["--image", str(path)]
        if request.json_schema is not None:
            schema = work / "schema.json"
            schema.write_text(json.dumps(request.json_schema))
            argv += ["--output-schema", str(schema)]
        argv.append("-")  # prompt on stdin
        return argv

    def env(self) -> dict[str, str]:
        return process.build_env({"CODEX_HOME": str(self.codex_home)})


def prompt(request: Request) -> str:
    """The text parts, in order. Images go in through --image, which attaches them to this prompt."""
    return "\n\n".join(part.text for part in request.content if isinstance(part, TextPart))


def toml_string(value: str) -> str:
    """A TOML basic string, so `-c key=value` never falls back to reading `value` as raw text."""
    out = []
    for char in value:
        if char in ('"', "\\"):
            out.append("\\" + char)
        elif char < " " or char == "\x7f":
            out.append(f"\\u{ord(char):04x}")
        else:
            out.append(char)
    return '"' + "".join(out) + '"'


def parse_output(ran: process.ProcessResult, native_model: str) -> Result:
    """Turn the --json events into a Result, or raise the error they describe."""
    events = []
    for raw in ran.stdout.splitlines():
        if not raw.strip():
            continue
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            raise _provider_error(ran, "codex printed output that is not --json events") from None
        if not isinstance(event, dict):
            raise _provider_error(ran, "codex printed output that is not --json events")
        events.append(event)

    done = next((e for e in reversed(events) if e.get("type") == "turn.completed"), None)
    if done is None:
        # "error" events also report retries ("Reconnecting... 2/5"); the last one is the final word.
        failure = next((e for e in reversed(events) if e.get("type") in ("turn.failed", "error")), None)
        if failure is not None:
            raise _failure_error(failure, ran)
        raise _provider_error(ran, f"codex exited with code {ran.returncode} and no completed turn")

    # The final answer is the last agent_message; earlier ones would be progress notes.
    messages = [
        item.get("text") for e in events if e.get("type") == "item.completed"
        and isinstance(item := e.get("item"), dict) and item.get("type") == "agent_message"
    ]
    if not messages or not isinstance(messages[-1], str):
        raise _provider_error(ran, "codex completed the turn with no reply")
    usage = done.get("usage") or {}
    return Result(
        text=messages[-1], native_model=native_model, stop="end_turn",
        input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
    )


def _failure_error(event: dict, ran: process.ProcessResult) -> TollfreeError:
    error = event.get("error")
    raw = str((error.get("message") if isinstance(error, dict) else event.get("message")) or "codex reported an error")
    status, message = _api_status(raw)
    message = message[:300]
    lowered = message.lower()
    if status in (401, 403) or "not logged in" in lowered or "sign in again" in lowered:
        return TollfreeError("logged_out", f"codex is not logged in: {message}", extra={"provider": "codex"})
    if status == 429 or "usage limit" in lowered:
        return TollfreeError("plan_limit", f"ChatGPT plan window used up: {message}")
    if status is not None and status >= 500:
        return TollfreeError("upstream_unavailable", f"OpenAI is unavailable: {message}", retry_after_s=30)
    return _provider_error(ran, message)


def _api_status(raw: str) -> tuple[int | None, str]:
    """The HTTP status and message of a failure. API errors arrive as the API's own JSON body."""
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        match = _PLAIN_STATUS.search(raw)
        return (int(match.group(1)) if match else None), raw
    if not isinstance(body, dict):
        return None, raw
    status = body.get("status")
    inner = body.get("error") if isinstance(body.get("error"), dict) else {}
    return (status if type(status) is int else None), str(inner.get("message") or raw)


def _provider_error(ran: process.ProcessResult, message: str) -> TollfreeError:
    tail = ran.stderr.decode(errors="replace").strip().splitlines()[-_STDERR_TAIL_LINES:]
    return TollfreeError("provider_error", message, extra={"stderr": "\n".join(tail)})
