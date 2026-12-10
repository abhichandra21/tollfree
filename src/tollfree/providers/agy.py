"""agy provider: one `agy` print-mode process per request.

Checked against agy 1.5.27; recordings are in tests/fixtures/agy/1.5.27.

The prompt goes in on stdin as one stream-json message. `-p` takes the prompt as an argument value
and has no stdin form, so tollfree uses `--input-format stream-json` instead, which reads the
prompt from stdin and requires `--output-format stream-json`. Its `result` event carries the same
fields as `--output-format json` (status, finished_reason, error, response, usage, conversation_id,
structured_output), and its `init` event names the model that served the call.

agy has no system-prompt flag, so a system prompt is prepended to the user text. It has no output
limit, so max_tokens is a hint (the api layer drops it). Each native id (for example
gemini-4-hydrogen-low) already fixes the thinking level, so `--effort` is never passed: agy can
resolve `--effort` to a different variant of the model, which would be a substitution.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from tollfree import process
from tollfree.api import ImagePart, Request, Result
from tollfree.errors import TollfreeError

log = logging.getLogger(__name__)

# agy's saved login, relative to HOME. Only its existence is checked; it is never read.
LOGIN_TOKEN_FILE = Path(".gemini/antigravity-cli/antigravity-oauth-token")
# agy's own --print-timeout fires this long before tollfree's deadline, so a slow call ends with a
# result event that names its conversation (for cleanup) instead of being killed.
PRINT_TIMEOUT_MARGIN_S = 15
CLEAN_TIMEOUT_S = 60.0
_STDERR_TAIL_LINES = 5
_IMAGE_EXTENSIONS = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "image/gif": "gif"}
# A level suffix such as " (High)" on an `agy models` display name.
_LEVEL_SUFFIX = re.compile(r" \((?:Low|Medium|High|XHigh|Max)\)$")


class AgyProvider:
    def __init__(self, *, binary: str = "agy"):
        self.binary = binary

    def unavailable_reason(self) -> str | None:
        if shutil.which(self.binary) is None:
            return "agy is not installed or not on PATH"
        if not (Path(os.environ.get("HOME", "")) / LOGIN_TOKEN_FILE).exists():
            return "agy is not logged in; run agy once on the host to sign in"
        return None

    async def run(self, request: Request) -> Result:
        schema = request.json_schema
        if schema is not None and schema.get("type") != "object":
            # agy 1.5.27 refuses such a schema at startup with exit code 1.
            raise TollfreeError("unsupported", f"{request.model.id} accepts only JSON schemas whose root is type object",
                                field=_schema_field(request))
        work = Path(tempfile.mkdtemp(prefix="tollfree-agy-"))  # mode 0700
        seen = _ConversationWatch()
        try:
            names = _write_images(request, work)
            ran = await process.run(
                self.argv(request, work),
                stdin=stdin_message(request, work, names),
                env=process.build_env(),
                cwd=work,
                timeout_s=request.model.timeout_s,
                idle_timeout_s=None,  # no read-idle limit for agy
                stop_on_line=seen.watch,
            )
        finally:
            # Also after a timeout or cancellation: the conversation id came in the first event.
            if seen.id:
                await self._clean(seen.id, work)
            shutil.rmtree(work, ignore_errors=True)
        return parse_output(ran)

    def argv(self, request: Request, work: Path) -> list[str]:
        print_timeout_s = max(1, int(request.model.timeout_s) - PRINT_TIMEOUT_MARGIN_S)
        argv = [
            self.binary,
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--sandbox",
            "--disable-slash-commands",  # a prompt starting with "/" is text, not an agy command
            "--add-dir", str(work),
            "--print-timeout", f"{print_timeout_s}s",
            "--model", request.model.native,
        ]
        if request.json_schema is not None:
            schema_file = work / "schema.json"
            schema_file.write_text(json.dumps(request.json_schema))
            argv += ["--json-schema", str(schema_file)]
        return argv

    async def read_usage(self) -> list[QuotaWindow]:
        """Run `agy usage --json` (no model call) and parse it. Raises TollfreeError when logged out."""
        work = Path(tempfile.mkdtemp(prefix="tollfree-agy-"))
        try:
            ran = await process.run([self.binary, "usage", "--json"], stdin=b"", env=process.build_env(), cwd=work,
                                    timeout_s=CLEAN_TIMEOUT_S, idle_timeout_s=None)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        if ran.returncode != 0:
            stderr = ran.stderr.decode(errors="replace")
            if "sign in" in stderr.lower():
                raise TollfreeError("logged_out", "agy is not logged in", extra={"provider": "agy"})
            raise _provider_error(ran, f"agy usage exited with code {ran.returncode}")
        return parse_agy_usage(ran.stdout.decode())

    async def _clean(self, conversation_id: str, work: Path) -> None:
        """Delete the saved conversation, so prompts and images do not pile up in agy's store."""
        try:
            ran = await process.run([self.binary, "conversations", "clean", "-y", conversation_id], stdin=b"",
                                    env=process.build_env(), cwd=work, timeout_s=CLEAN_TIMEOUT_S, idle_timeout_s=None)
        except TollfreeError as exc:
            log.warning("agy conversation %s was not cleaned: %s", conversation_id, exc.message)
            return
        if ran.returncode != 0:
            log.warning("agy conversation %s was not cleaned: exit code %d", conversation_id, ran.returncode)


# ---------------------------------------------------------------- input


def _write_images(request: Request, work: Path) -> list[str]:
    names = []
    for part in request.content:
        if isinstance(part, ImagePart):
            name = f"img_{len(names) + 1:02d}.{_IMAGE_EXTENSIONS[part.media_type]}"
            (work / name).write_bytes(part.data)
            names.append(name)
    return names


def build_prompt(request: Request, work: Path, image_names: list[str]) -> str:
    """System prompt (agy has no flag for one), then the user parts in order, images as markers."""
    pieces = [request.system] if request.system else []
    images = iter(image_names)
    for part in request.content:
        pieces.append(f"[image {next(images)}]" if isinstance(part, ImagePart) else part.text)
    if image_names:
        pieces.append(
            f"The images marked [image ...] above are files in the folder {work}, named {', '.join(image_names)}. "
            "Open and look at every one of them before answering. Do not use any other tool or file."
        )
    else:
        pieces.append("Do not use any tool or file.")
    return "\n\n".join(pieces)


def stdin_message(request: Request, work: Path, image_names: list[str]) -> bytes:
    message = {"event": "user", "message": {"role": "user", "content": build_prompt(request, work, image_names)}}
    return (json.dumps(message) + "\n").encode()


def _schema_field(request: Request) -> str:
    return "response_format.json_schema.schema" if request.api == "openai" else "output_config.format.schema"


class _ConversationWatch:
    """Remembers the conversation id from the first stdout event that names one."""

    def __init__(self) -> None:
        self.id: str | None = None

    def watch(self, line: bytes) -> bool:
        if self.id is None and b'"conversation_id"' in line:
            try:
                self.id = _conversation_id(json.loads(line)) or None
            except (json.JSONDecodeError, AttributeError):
                pass
        return False  # never ends the run early


def _conversation_id(event: dict) -> str | None:
    if event.get("conversation_id"):
        return event["conversation_id"]
    for key in ("step_update", "result"):
        inner = event.get(key)
        if isinstance(inner, dict) and inner.get("conversation_id"):
            return inner["conversation_id"]
    return None


# ---------------------------------------------------------------- output


def parse_output(ran: process.ProcessResult) -> Result:
    events = []
    for raw in ran.stdout.splitlines():
        if not raw.startswith(b"{"):
            continue  # agy's machine-readable lines are JSON objects; anything else is not output
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            raise _provider_error(ran, "agy printed a line that is not valid stream-json") from None
        if isinstance(event, dict):
            events.append(event)

    final = next((e["result"] for e in reversed(events) if e.get("event") == "result" and isinstance(e.get("result"), dict)), None)
    if final is None:
        raise _provider_error(ran, f"agy exited with code {ran.returncode} and no result")
    # print_timeout reports status SUCCESS with a partial response, so it is checked first.
    if final.get("finished_reason") == "print_timeout":
        raise TollfreeError("timeout", "agy reached its --print-timeout; the partial reply is discarded")
    if final.get("status") != "SUCCESS" or final.get("finished_reason"):
        raise _result_error(final, ran)

    init = next((e.get("init") for e in events if e.get("event") == "init"), None) or {}
    model = init.get("model")
    if not model:
        raise _provider_error(ran, "agy did not report which model served the request")

    if final.get("structured_output") is not None:
        # --json-schema: `response` holds prose and the JSON; structured_output is the JSON alone.
        text = json.dumps(final["structured_output"])
    else:
        text = str(final.get("response") or "").rstrip()
    usage = final.get("usage") or {}
    input_tokens = None
    if "input_tokens" in usage:
        # agy counts cache reads apart from input_tokens; together they are the whole prompt.
        input_tokens = (usage.get("input_tokens") or 0) + (usage.get("cache_read_tokens") or 0)
    # agy has no output limit and reports no refusal, so every completed reply is end_turn.
    return Result(text=text, native_model=model, stop="end_turn", input_tokens=input_tokens,
                  output_tokens=usage.get("output_tokens"))


def _result_error(final: dict, ran: process.ProcessResult) -> TollfreeError:
    message = str(final.get("error") or final.get("finished_reason") or final.get("status") or "agy reported an error")
    first_line = message.splitlines()[0][:300] if message.strip() else "agy reported an error"
    lowered = message.lower()
    code = _agy_error_status(ran.stderr)
    if code == "UNAUTHENTICATED" or "authentication" in lowered or "sign in" in lowered:
        return TollfreeError("logged_out", f"agy is not logged in: {first_line}", extra={"provider": "agy"})
    if "not recognized as a known model" in lowered:
        return TollfreeError("unsupported", f"agy does not offer this model: {first_line}", field="model")
    # Not yet seen from agy 1.5.27; mapped from the gRPC status its AGY_ERROR line carries.
    if code == "RESOURCE_EXHAUSTED":
        return TollfreeError("plan_limit", f"agy quota used up: {first_line}")
    if code == "UNAVAILABLE":
        return TollfreeError("upstream_unavailable", f"agy's service is unavailable: {first_line}", retry_after_s=30)
    return _provider_error(ran, f"agy failed: {first_line}")


def _agy_error_status(stderr: bytes) -> str | None:
    """The `status` of the last `AGY_ERROR: {...}` line agy writes to stderr, if any."""
    for line in reversed(stderr.decode(errors="replace").splitlines()):
        if line.startswith("AGY_ERROR: "):
            try:
                return json.loads(line[len("AGY_ERROR: "):]).get("status")
            except (json.JSONDecodeError, AttributeError):
                return None
    return None


def _provider_error(ran: process.ProcessResult, message: str) -> TollfreeError:
    tail = ran.stderr.decode(errors="replace").strip().splitlines()[-_STDERR_TAIL_LINES:]
    return TollfreeError("provider_error", message, extra={"stderr": "\n".join(tail)})


# ---------------------------------------------------------------- usage, for the guard


@dataclass(frozen=True)
class QuotaWindow:
    """One agy quota window. agy has two groups (Gemini; Claude and GPT), each with two windows.

    group: agy's group name, for example "Gemini Models".
    window: agy's window name, "weekly" or "5h".
    percent_used: 100 minus agy's remaining percent.
    resets_at: when the window refills; None when agy gives no time (seen on an unused window).
    models: display names of the models that share this group's quota, as `agy models` shows them
        without the level suffix, for example "Gemini 4 Neon".
    """

    group: str
    window: str
    percent_used: float
    resets_at: datetime | None
    models: tuple[str, ...]


def parse_agy_usage(json_text: str) -> list[QuotaWindow]:
    """Windows from `agy usage --json`. Raises ValueError if the output has no quota groups."""
    data = json.loads(json_text)
    groups = (((data.get("command") or {}).get("data") or {}).get("groups")) if isinstance(data, dict) else None
    if not isinstance(groups, list) or not groups:
        raise ValueError("agy usage output has no quota groups")
    windows = []
    for group in groups:
        name = group.get("name") or ""
        _, _, listed = str(group.get("description") or "").partition(":")
        models = tuple(m.strip() for m in listed.split(",") if m.strip())
        for bucket in group.get("buckets") or []:
            remaining = bucket.get("remaining_fraction")
            if not isinstance(remaining, (int, float)):
                continue  # no reading for this window; never treated as 0%
            reset = bucket.get("reset_time")
            windows.append(QuotaWindow(
                group=name,
                window=bucket.get("window") or bucket.get("id") or "",
                percent_used=round(100.0 * (1.0 - remaining), 2),
                resets_at=datetime.fromisoformat(reset) if reset else None,
                models=models,
            ))
    return windows


def parse_agy_models(text: str) -> dict[str, str]:
    """Native id -> display name, from `agy models` (tab-separated lines after a status line)."""
    models = {}
    for line in text.splitlines():
        native, sep, display = line.partition("\t")
        if sep and native.strip() and display.strip():
            models[native.strip()] = display.strip()
    return models


def quota_group(windows: list[QuotaWindow], models_text: str, native: str) -> str | None:
    """Which quota group serves `native`, or None if agy does not say."""
    display = parse_agy_models(models_text).get(native)
    if display is None:
        return None
    base = _LEVEL_SUFFIX.sub("", display)
    for window in windows:
        if display in window.models or base in window.models:
            return window.group
    return None
