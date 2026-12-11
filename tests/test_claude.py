"""claude provider against a fake `claude` that replays output recorded from Claude Code 2.1.335."""

import base64
import dataclasses
import json
import time
from pathlib import Path

import httpx
import pytest

from tollfree import process
from tollfree.api import parse_anthropic, parse_openai
from tollfree.app import create_app
from tollfree.errors import TollfreeError
from tollfree.guard import Guard, UsageReading, Window
from tollfree.providers.claude import ClaudeProvider, is_resume_event, parse_login_status, parse_output
from tests.helpers import API_KEY, IMAGE_B64, make_config
from tests.test_process import assert_gone

pytestmark = pytest.mark.anyio

FIXTURES = Path(__file__).parent / "fixtures" / "claude" / "2.1.335"
SCHEMA = {"type": "object", "properties": {"mammal": {"type": "boolean"}, "reason": {"type": "string"}},
          "required": ["mammal", "reason"], "additionalProperties": False}


def auth_status(status=FIXTURES / "auth_status.stdout", calls=None):
    """Shell lines that answer `claude auth status` (and `--version`) like 2.1.335, before the model-call part
    of a fake runs. Each status call appends a line to `calls`, if given."""
    count = f'echo "$@" >> {calls}\n' if calls else ""
    return (
        f'if [ "$1" = auth ]; then\n{count}cat {status}\nexit 0\nfi\n'
        f'if [ "$1" = --version ]; then\ncat {FIXTURES / "version.stdout"}\nexit 0\nfi\n'
    )


AUTH_OK = auth_status()


class FakeClaude:
    """Installs a fake `claude` that records its argv, stdin, env and cwd, then replays a fixture.
    `auth status` answers with `login` (the recorded claude.ai login by default) and is logged to status_calls."""

    def __init__(self, fake_bin, tmp_path, fixture: str, *, hang_after=False, exit_code=0, stderr="", upstream=1,
                 login=FIXTURES / "auth_status.stdout"):
        self.dir = tmp_path / "rec"
        self.dir.mkdir()
        # A hanging fake starts its child first, like a CLI that is already running when killed.
        child = f"sleep 30 &\necho $! > {self.dir}/child\n" if hang_after else ""
        hang = "while true; do sleep 1; done\n" if hang_after else ""
        # Like the real CLI: one "[API REQUEST] /v1/messages" debug line per model request.
        debug = (
            'dbg=""; prev=""; for a in "$@"; do [ "$prev" = "--debug-file" ] && dbg="$a"; prev="$a"; done\n'
            + "".join(f'echo "2026-12-09T16:35:3{i}.000Z [DEBUG] [API REQUEST] /v1/messages x-client-request-id=r{i}" >> "$dbg"\n'
                      for i in range(upstream))
        )
        fake_bin.write("claude", (
            f"{auth_status(login, self.dir / 'status_calls')}"
            f"{child}"
            f"{debug}"
            f'printf "%s\\n" "$@" > {self.dir}/argv\n'
            f"cat > {self.dir}/stdin\n"
            f"env > {self.dir}/env\n"
            f"pwd > {self.dir}/cwd\n"
            f"ls -ld . | cut -c1-10 > {self.dir}/mode\n"
            f"echo $$ > {self.dir}/pid\n"
            f"cat {FIXTURES / fixture}\n"
            f"printf '%s' '{stderr}' >&2\n"
            f"{hang}"
            f"exit {exit_code}\n"
        ))

    def argv(self):
        return (self.dir / "argv").read_text().splitlines()

    def stdin(self):
        return json.loads((self.dir / "stdin").read_text())

    def env(self):
        return dict(line.split("=", 1) for line in (self.dir / "env").read_text().splitlines() if "=" in line)


def request(model="claude/haiku-5-5", **fields):
    body = {"model": model, "max_tokens": 300, "messages": [{"role": "user", "content": "hi"}]}
    body.update(fields)
    return parse_anthropic(body, {}, make_config().models, "req_test")


# Before the recorded windows reset (five_hour at 1796841000), so readings count as current.
NOW = 1796830000.0


def make_guard(stop_at_percent=80):
    guard = Guard(clock=lambda: NOW)
    guard.add_scope("claude", provider="claude", stop_at_percent=stop_at_percent)
    return guard


def provider(tmp_path, guard=None):
    return ClaudeProvider(tmp_path / "state" / "claude", guard or make_guard())


async def test_plain_reply(fake_bin, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-must-not-leak")
    fake = FakeClaude(fake_bin, tmp_path, "plain.jsonl")
    result = await provider(tmp_path).run(request(system="Be terse."))
    assert (result.text, result.native_model, result.stop) == ("pong", "claude-haiku-5-5", "end_turn")
    assert (result.input_tokens, result.output_tokens) == (600, 4)

    argv = fake.argv()
    for flag in ("-p", "--verbose", "--strict-mcp-config", "--no-session-persistence"):
        assert flag in argv
    pairs = dict(zip(argv, argv[1:]))
    assert pairs["--output-format"] == "stream-json"
    assert pairs["--input-format"] == "stream-json"
    assert pairs["--model"] == "claude-haiku-5-5"
    assert pairs["--max-turns"] == "1"
    assert pairs["--tools"] == ""
    assert pairs["--setting-sources"] == ""
    assert pairs["--effort"] == "low"  # the model's default_thinking
    assert "--fallback-model" not in argv and "--bare" not in argv and "--json-schema" not in argv
    assert "hi" not in argv  # the prompt goes in on stdin

    assert fake.stdin() == {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}}
    env = fake.env()
    assert env["CLAUDE_CONFIG_DIR"] == str(tmp_path / "state" / "claude")
    assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "300"
    assert env["CLAUDE_CODE_MAX_RETRIES"] == "0"
    for name in ("CLAUDE_CODE_DISABLE_AUTO_MEMORY", "CLAUDE_CODE_DISABLE_CLAUDE_MDS", "CLAUDE_CODE_DISABLE_FILE_MENTIONS", "DISABLE_AUTOUPDATER"):
        assert env[name] == "1"
    assert "ANTHROPIC_API_KEY" not in env
    assert "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC" not in env
    assert "MAX_THINKING_TOKENS" not in env  # haiku-5-5 cannot turn thinking off


async def test_system_prompt_file_and_temp_folder(fake_bin, tmp_path):
    fake = FakeClaude(fake_bin, tmp_path, "plain.jsonl")
    await provider(tmp_path).run(request(system="Be terse."))
    work = Path((fake.dir / "cwd").read_text().strip()).resolve()
    assert (fake.dir / "mode").read_text().strip() == "drwx------"
    pairs = dict(zip(fake.argv(), fake.argv()[1:]))
    assert Path(pairs["--system-prompt-file"]).resolve() == work / "system.txt"
    assert not work.exists()  # deleted after the run


async def test_effort_passed_through(fake_bin, tmp_path):
    fake = FakeClaude(fake_bin, tmp_path, "plain.jsonl")
    await provider(tmp_path).run(request(thinking={"type": "between_tools"}, output_config={"effort": "high"}))
    assert dict(zip(fake.argv(), fake.argv()[1:]))["--effort"] == "high"


async def test_image_request(fake_bin, tmp_path):
    fake = FakeClaude(fake_bin, tmp_path, "image.jsonl")
    content = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": IMAGE_B64}},
        {"type": "text", "text": "What color?"},
    ]
    result = await provider(tmp_path).run(request(messages=[{"role": "user", "content": content}]))
    assert result.text == "Red"
    blocks = fake.stdin()["message"]["content"]
    assert blocks[0] == {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": IMAGE_B64}}
    assert base64.b64decode(blocks[0]["source"]["data"]) == base64.b64decode(IMAGE_B64)


async def test_json_schema_reply(fake_bin, tmp_path):
    fake = FakeClaude(fake_bin, tmp_path, "json_schema.jsonl")
    result = await provider(tmp_path).run(request(output_config={"format": {"type": "json_schema", "schema": SCHEMA}}))
    assert result.stop == "end_turn"
    assert json.loads(result.text)["mammal"] is True
    assert json.loads(dict(zip(fake.argv(), fake.argv()[1:]))["--json-schema"]) == SCHEMA
    # A reply written as text instead of a StructuredOutput call gets one CLI nudge, which needs a 2nd turn.
    assert dict(zip(fake.argv(), fake.argv()[1:]))["--max-turns"] == "2"


def test_nudged_json_schema_reply_returns_the_structured_output():
    """DERIVED from a 2.1.345 run: generation 1 wrote the JSON as text, the CLI sent its
    structured-output-enforce nudge, and generation 2 called StructuredOutput."""
    answer = {"mammal": True, "reason": "fur"}
    events = [
        {"type": "system", "subtype": "init", "model": "claude-sonnet-5-5"},
        {"type": "assistant", "message": {"id": "msg_1", "model": "claude-sonnet-5-5",
                                          "content": [{"type": "text", "text": '{"mammal": true}'}]}},
        {"type": "user", "isSynthetic": True, "message": {"role": "user", "content": [
            {"type": "text", "text": "[structured-output-enforce] You MUST call the StructuredOutput tool to complete this request. Call this tool now."}]}},
        {"type": "assistant", "message": {"id": "msg_2", "model": "claude-sonnet-5-5",
                                          "content": [{"type": "tool_use", "name": "StructuredOutput", "input": answer}]}},
        {"type": "result", "subtype": "success", "is_error": False, "stop_reason": "tool_use", "num_turns": 3,
         "structured_output": answer, "usage": {"input_tokens": 4, "cache_read_input_tokens": 41788, "output_tokens": 2936}},
    ]
    result = parse_output(process.ProcessResult(0, "".join(json.dumps(e) + "\n" for e in events).encode(), b""))
    assert (json.loads(result.text), result.stop) == (answer, "end_turn")
    assert (result.input_tokens, result.output_tokens) == (41792, 2936)


async def test_max_tokens_autoresume_is_cut_at_first_generation(fake_bin, tmp_path):
    """2.1.335 re-calls the model after a max_tokens stop; tollfree kills it and keeps generation 1."""
    fake = FakeClaude(fake_bin, tmp_path, "max_tokens_autoresume.jsonl", hang_after=True)
    started = time.monotonic()
    result = await provider(tmp_path).run(request(max_tokens=5))
    assert (result.text, result.stop, result.native_model) == ("1 2 3", "max_tokens", "claude-haiku-5-5")
    assert result.output_tokens is None and result.input_tokens == 607
    assert time.monotonic() - started < 5
    assert_gone(int((fake.dir / "pid").read_text()))
    assert_gone(int((fake.dir / "child").read_text()))


async def test_max_tokens_through_both_apis(fake_bin, tmp_path):
    FakeClaude(fake_bin, tmp_path, "max_tokens_autoresume.jsonl", hang_after=True)
    app = create_app(make_config(), API_KEY, {"claude": provider(tmp_path)})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        headers = {"x-api-key": API_KEY}
        an = await client.post("/v1/messages", headers=headers, json={
            "model": "claude/haiku-5-5", "max_tokens": 5, "messages": [{"role": "user", "content": "count"}]})
        oa = await client.post("/v1/chat/completions", headers=headers, json={
            "model": "claude/haiku-5-5", "max_tokens": 5, "messages": [{"role": "user", "content": "count"}]})
    assert an.status_code == oa.status_code == 200
    assert an.json()["stop_reason"] == "max_tokens"
    assert an.json()["content"][0]["text"] == "1 2 3"
    assert an.headers["tollfree-usage"] == "unavailable"
    assert oa.json()["choices"][0]["finish_reason"] == "length"


async def test_plain_reply_through_app(fake_bin, tmp_path):
    FakeClaude(fake_bin, tmp_path, "plain.jsonl")
    app = create_app(make_config(), API_KEY, {"claude": provider(tmp_path)})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        response = await client.post("/v1/messages", headers={"x-api-key": API_KEY}, json={
            "model": "claude/haiku-5-5", "max_tokens": 50, "messages": [{"role": "user", "content": "ping"}],
            "thinking": {"type": "disabled"}})
    assert response.status_code == 200
    assert response.headers["tollfree-native-model"] == "claude-haiku-5-5"
    assert response.headers["tollfree-ignored"] == "thinking"
    assert response.json()["usage"] == {"input_tokens": 600, "output_tokens": 4}


async def test_garbage_output_is_provider_error(fake_bin, tmp_path):
    fake_bin.write("claude", AUTH_OK + "cat > /dev/null\necho 'not json at all'\necho 'boom' >&2\n")
    with pytest.raises(TollfreeError) as err:
        await provider(tmp_path).run(request())
    assert err.value.type == "provider_error"
    assert err.value.extra["stderr"] == "boom"


@pytest.mark.parametrize("line", [b"[]", b'"text"', b"42", b"null"])
def test_json_that_is_not_an_object_is_provider_error(line):
    with pytest.raises(TollfreeError) as err:
        parse_output(process.ProcessResult(0, line + b"\n", b""))
    assert err.value.type == "provider_error"


@pytest.mark.parametrize("line", [
    b'["isSynthetic"]',
    b'"isSynthetic"',
    b'{"isSynthetic": true, "type": "user", "message": ["x"]}',
    b'{"isSynthetic": true, "type": "user", "message": {"content": 5}}',
    b'{"isSynthetic": true, "type": "user", "message": {"content": "Output token limit hit"}}',
])
def test_resume_check_ignores_lines_that_are_not_resume_events(line):
    # It runs inside the stdout reader, so it must answer False, never raise.
    assert is_resume_event(line) is False


async def test_crash_without_result_is_provider_error(fake_bin, tmp_path):
    fake_bin.write("claude", AUTH_OK + "cat > /dev/null\necho 'Segmentation fault' >&2\nexit 139\n")
    with pytest.raises(TollfreeError) as err:
        await provider(tmp_path).run(request())
    assert err.value.type == "provider_error"
    assert "139" in err.value.message
    assert "hi" not in err.value.message


def test_cli_not_installed_is_provider_missing(fake_bin, tmp_path):
    import asyncio
    with pytest.raises(TollfreeError) as err:
        asyncio.run(provider(tmp_path).run(request()))
    assert err.value.type == "provider_missing"


# Error results below are DERIVED from the recorded 2.1.335 result event (same fields, different
# values), because these failures cannot be triggered safely on a live plan. Re-record when seen.

def _error_output(status, text, rate_limit=None):
    lines = [json.dumps({"type": "system", "subtype": "init", "model": "claude-haiku-5-5", "apiKeySource": "none"})]
    if rate_limit is not None:
        lines.append(json.dumps({"type": "rate_limit_event", "rate_limit_info": rate_limit}))
    lines.append(json.dumps({"type": "result", "subtype": "success", "is_error": True, "api_error_status": status,
                             "result": text, "stop_reason": "stop_sequence", "terminal_reason": "api_error"}))
    return process.ProcessResult(1, ("\n".join(lines) + "\n").encode(), b"")


@pytest.mark.parametrize("status, text, error_type", [
    (401, "Invalid authentication credentials", "logged_out"),
    (None, "Not logged in - Please run /login", "logged_out"),
    (402, "Credit balance is too low", "billing"),
    (400, "Third-party apps now draw from your extra usage", "billing"),
    (529, "Overloaded", "upstream_unavailable"),
    (500, "Internal server error", "upstream_unavailable"),
    (400, "Something else", "provider_error"),
])
def test_result_errors_map_to_section_9(status, text, error_type):
    with pytest.raises(TollfreeError) as err:
        parse_output(_error_output(status, text))
    assert err.value.type == error_type


def test_error_without_result_text_says_what_claude_reported():
    """Seen on 2.1.345 when a schema reply ran out of turns: no result text and no API status, only
    the subtype and errors fields."""
    final = {"type": "result", "subtype": "error_max_turns", "is_error": True, "stop_reason": "end_turn",
             "terminal_reason": "max_turns", "errors": ["Reached maximum number of turns (1)"]}
    with pytest.raises(TollfreeError) as err:
        parse_output(process.ProcessResult(1, (json.dumps(final) + "\n").encode(), b""))
    assert err.value.type == "provider_error"
    assert "error_max_turns" in err.value.message
    assert "Reached maximum number of turns (1)" in err.value.message
    assert "max_turns" in err.value.message and "end_turn" in err.value.message


def test_plan_limit_carries_reset_time():
    resets = int(time.time()) + 3600
    info = {"status": "rejected", "resetsAt": resets, "rateLimitType": "five_hour", "isUsingOverage": False}
    with pytest.raises(TollfreeError) as err:
        parse_output(_error_output(429, "You've hit your limit", info))
    assert err.value.type == "plan_limit"
    assert err.value.extra["window"] == "five_hour"
    assert 3500 < err.value.retry_after_s <= 3600
    assert err.value.extra["resets_at"].startswith(time.strftime("%Y-", time.gmtime(resets)))


# Guard. Overage and plan-limit outputs are DERIVED from the
# recorded plain.jsonl (same events, edited values), since neither can be triggered safely.

def _edited_fixture(tmp_path, name, edit):
    lines = []
    for raw in (FIXTURES / name).read_text().splitlines():
        event = json.loads(raw)
        if event.get("type") == "rate_limit_event":
            edit(event["rate_limit_info"])
        lines.append(json.dumps(event))
    path = tmp_path / f"edited-{name}"
    path.write_text("\n".join(lines) + "\n")
    return path


async def test_reading_is_recorded_from_rate_limit_event(fake_bin, tmp_path):
    FakeClaude(fake_bin, tmp_path, "plain.jsonl")
    guard = make_guard()
    await provider(tmp_path, guard).run(request())
    state = guard.snapshot("claude")["claude"]
    assert (state["status"], state["percent"], state["blocked"]) == ("ok", 16, False)
    assert set(state["windows"]) == {"five_hour", "seven_day"}


async def test_overage_discards_reply_and_blocks_the_next_call(fake_bin, tmp_path):
    def overage(info):
        info["isUsingOverage"] = True
        info["unifiedWindows"]["five_hour"]["utilization"] = 1.0
    fake = FakeClaude(fake_bin, tmp_path, _edited_fixture(tmp_path, "plain.jsonl", overage))
    guard = make_guard()
    claude = provider(tmp_path, guard)
    with pytest.raises(TollfreeError) as err:
        await claude.run(request())
    assert err.value.type == "billing"
    assert "pong" not in err.value.message

    (fake.dir / "argv").unlink()
    with pytest.raises(TollfreeError) as err:
        await claude.run(request())
    assert err.value.type == "billing"
    assert not (fake.dir / "argv").exists()  # refused before anything was spawned
    assert claude.unavailable_reason().startswith("cut off (billing) until 2026-")


async def test_overage_reading_survives_a_timeout(fake_bin, tmp_path):
    """The CLI reports overage, then hangs: the call times out, and Claude is still blocked."""
    def overage(info):
        info["isUsingOverage"] = True
        info["unifiedWindows"]["five_hour"]["utilization"] = 1.0
    fake = FakeClaude(fake_bin, tmp_path, _edited_fixture(tmp_path, "plain.jsonl", overage), hang_after=True)
    guard = make_guard()
    claude = provider(tmp_path, guard)
    slow = request()
    slow = dataclasses.replace(slow, model=dataclasses.replace(slow.model, timeout_s=2))
    with pytest.raises(TollfreeError) as err:
        await claude.run(slow)
    assert err.value.type == "timeout"

    (fake.dir / "argv").unlink()
    with pytest.raises(TollfreeError) as err:
        await claude.run(slow)  # the short deadline keeps a failing run quick
    assert err.value.type == "billing"
    assert not (fake.dir / "argv").exists()  # refused before anything was spawned


@pytest.mark.parametrize("api, field", [
    ("anthropic", "output_config.format.schema"),
    ("openai", "response_format.json_schema.schema"),
])
async def test_oversized_json_schema_is_rejected_before_running(fake_bin, tmp_path, api, field):
    # --json-schema goes in as one argument; Linux refuses one over 128 KiB.
    fake = FakeClaude(fake_bin, tmp_path, "json_schema.jsonl")
    big = dict(SCHEMA, description="x" * process.MAX_ARG_BYTES)
    messages = [{"role": "user", "content": "hi"}]
    if api == "anthropic":
        body = {"model": "claude/haiku-5-5", "max_tokens": 300, "messages": messages,
                "output_config": {"format": {"type": "json_schema", "schema": big}}}
        parsed = parse_anthropic(body, {}, make_config().models, "req_big")
    else:
        body = {"model": "claude/haiku-5-5", "max_tokens": 300, "messages": messages,
                "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": big}}}
        parsed = parse_openai(body, make_config().models, "req_big")
    with pytest.raises(TollfreeError) as err:
        await provider(tmp_path).run(parsed)
    assert (err.value.type, err.value.field) == ("unsupported", field)
    assert not (fake.dir / "argv").exists()


async def test_cutoff_refuses_before_spawning(fake_bin, tmp_path):
    fake = FakeClaude(fake_bin, tmp_path, "plain.jsonl")
    guard = make_guard(stop_at_percent=80)
    guard.record("claude", UsageReading((Window("five_hour", 85.0, NOW + 600),), False, NOW))
    claude = provider(tmp_path, guard)
    with pytest.raises(TollfreeError) as err:
        await claude.run(request())
    assert err.value.type == "usage_reserve"
    assert err.value.retry_after_s == 600
    assert not (fake.dir / "argv").exists()
    assert claude.unavailable_reason().startswith("cut off (usage_reserve)")


async def test_plan_limit_failure_still_stores_its_reading(fake_bin, tmp_path):
    resets = NOW + 1800
    lines = [
        {"type": "rate_limit_event", "rate_limit_info": {
            "status": "rejected", "resetsAt": resets, "rateLimitType": "five_hour", "isUsingOverage": False,
            "unifiedWindows": {"five_hour": {"utilization": 1.0, "resetsAt": resets, "status": "rejected"}}}},
        {"type": "result", "subtype": "success", "is_error": True, "api_error_status": 429,
         "result": "You've hit your limit", "stop_reason": "stop_sequence"},
    ]
    path = tmp_path / "plan_limit.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    FakeClaude(fake_bin, tmp_path, path, exit_code=1)
    guard = make_guard()
    with pytest.raises(TollfreeError) as err:
        await provider(tmp_path, guard).run(request())
    assert err.value.type == "plan_limit"
    state = guard.snapshot("claude")["claude"]
    assert (state["percent"], state["status"]) == (100, "usage_reserve")


async def test_failed_first_call_releases_the_probe_slot(fake_bin, tmp_path):
    """With no reading yet, one call at a time; a crash must not leave the slot taken."""
    fake_bin.write("claude", AUTH_OK + "cat > /dev/null\nexit 139\n")
    guard = make_guard()
    claude = provider(tmp_path, guard)
    for _ in range(2):
        with pytest.raises(TollfreeError) as err:
            await claude.run(request())
        assert err.value.type == "provider_error"  # never 503 busy
    assert guard.snapshot("claude")["claude"]["status"] == "no_reading"


async def test_health_reports_claude_usage(fake_bin, tmp_path):
    FakeClaude(fake_bin, tmp_path, "plain.jsonl")
    guard = make_guard()
    app = create_app(make_config(), API_KEY, {"claude": provider(tmp_path, guard)}, guard)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        headers = {"x-api-key": API_KEY}
        before = (await client.get("/health", headers=headers)).json()["providers"]
        await client.post("/v1/messages", headers=headers, json={
            "model": "claude/haiku-5-5", "max_tokens": 50, "messages": [{"role": "user", "content": "ping"}]})
        after = (await client.get("/health", headers=headers)).json()["providers"]
    assert before["claude"]["usage"]["claude"]["status"] == "no_reading"
    assert after["claude"]["usage"]["claude"]["percent"] == 16
    assert after["codex"]["usage"] is None


def test_main_gives_claude_and_health_one_guard():
    from tollfree.__main__ import build_providers
    config = make_config()
    guard, providers = build_providers(config)
    assert providers["claude"].guard is guard
    assert providers["claude"].config_dir == config.state_dir / "claude"
    assert guard.snapshot("claude")["claude"]["stop_at_percent"] == config.providers["claude"].stop_at_percent


async def test_upstream_requests_header_counts_debug_log_lines(fake_bin, tmp_path):
    FakeClaude(fake_bin, tmp_path, "plain.jsonl", upstream=1)
    app = create_app(make_config(), API_KEY, {"claude": provider(tmp_path)})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        response = await client.post("/v1/messages", headers={"x-api-key": API_KEY}, json={
            "model": "claude/haiku-5-5", "max_tokens": 50, "messages": [{"role": "user", "content": "ping"}]})
    assert response.headers["tollfree-upstream-requests"] == "1"


async def test_upstream_requests_on_a_truncated_call(fake_bin, tmp_path):
    fake = FakeClaude(fake_bin, tmp_path, "max_tokens_autoresume.jsonl", hang_after=True, upstream=2)
    result = await provider(tmp_path).run(request(max_tokens=5))
    assert (result.stop, result.upstream_requests) == ("max_tokens", 2)
    work = Path((fake.dir / "cwd").read_text().strip()).resolve()
    assert Path(dict(zip(fake.argv(), fake.argv()[1:]))["--debug-file"]).resolve() == work / "debug.log"
    assert not work.exists()  # the debug log goes with the temp folder


async def test_no_debug_log_means_no_header(fake_bin, tmp_path):
    FakeClaude(fake_bin, tmp_path, "plain.jsonl", upstream=0)
    app = create_app(make_config(), API_KEY, {"claude": provider(tmp_path)})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        response = await client.post("/v1/messages", headers={"x-api-key": API_KEY}, json={
            "model": "claude/haiku-5-5", "max_tokens": 50, "messages": [{"role": "user", "content": "ping"}]})
    assert response.status_code == 200
    assert "tollfree-upstream-requests" not in response.headers


# Paid-usage guard. Only the claude.ai login was recorded (auth_status.stdout, 2.1.335, email and org
# replaced). The others are DERIVED from it (same fields, edited values); re-record when seen.

def _status(tmp_path, **edits):
    status = json.loads((FIXTURES / "auth_status.stdout").read_text())
    status.update(edits)
    path = tmp_path / "status.json"
    path.write_text(json.dumps(status, indent=2) + "\n")
    return path


NOT_A_SUBSCRIPTION = [
    pytest.param({"authMethod": "api_key", "subscriptionType": None}, "api_key", id="api_key"),
    pytest.param({"apiProvider": "bedrock"}, "api_key", id="bedrock"),
    pytest.param({"loggedIn": False, "authMethod": "none"}, "logged_out", id="logged_out"),
]


@pytest.mark.parametrize("edits, state", [pytest.param({}, "subscription", id="recorded"), *NOT_A_SUBSCRIPTION])
def test_parse_login_status(tmp_path, edits, state):
    assert parse_login_status(_status(tmp_path, **edits).read_bytes()) == state


@pytest.mark.parametrize("stdout", [b"", b"Not JSON", b"[]", b'{"authMethod": "claude.ai"}'])
def test_unreadable_login_status_is_unknown(stdout):
    assert parse_login_status(stdout) == "unknown"


@pytest.mark.parametrize("edits, state", NOT_A_SUBSCRIPTION)
async def test_first_call_refuses_a_login_that_is_not_a_subscription(fake_bin, tmp_path, edits, state):
    fake = FakeClaude(fake_bin, tmp_path, "plain.jsonl", login=_status(tmp_path, **edits))
    with pytest.raises(TollfreeError) as err:
        await provider(tmp_path).run(request())
    assert (err.value.type, err.value.status) == ("logged_out", 401)
    assert err.value.extra == {"provider": "claude"}
    assert state in err.value.message
    assert (fake.dir / "status_calls").read_text() == "auth status --json\n"
    assert not (fake.dir / "argv").exists()  # no model process was spawned


async def test_unreadable_login_status_refuses_the_call(fake_bin, tmp_path):
    bad = tmp_path / "bad.txt"
    bad.write_text("Something went wrong\n")
    fake = FakeClaude(fake_bin, tmp_path, "plain.jsonl", login=bad)
    with pytest.raises(TollfreeError) as err:
        await provider(tmp_path).run(request())
    assert err.value.type == "logged_out"
    assert not (fake.dir / "argv").exists()


async def test_subscription_login_is_checked_once(fake_bin, tmp_path):
    fake = FakeClaude(fake_bin, tmp_path, "plain.jsonl")
    claude = provider(tmp_path)
    for _ in range(2):
        assert (await claude.run(request())).text == "pong"
    assert (fake.dir / "status_calls").read_text() == "auth status --json\n"


async def test_api_key_login_through_the_app(fake_bin, tmp_path):
    fake = FakeClaude(fake_bin, tmp_path, "plain.jsonl", login=_status(tmp_path, authMethod="api_key"))
    app = create_app(make_config(), API_KEY, {"claude": provider(tmp_path)})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        headers = {"x-api-key": API_KEY}
        response = await client.post("/v1/messages", headers=headers, json={
            "model": "claude/haiku-5-5", "max_tokens": 50, "messages": [{"role": "user", "content": "ping"}]})
        models = (await client.get("/v1/models", headers=headers)).json()["data"]
    assert response.status_code == 401
    assert response.json()["error"]["type"] == "logged_out"
    assert response.headers["x-should-retry"] == "false"
    assert not (fake.dir / "argv").exists()
    haiku = next(m for m in models if m["id"] == "claude/haiku-5-5")
    assert haiku["available"] is False
    assert haiku["unavailable_reason"].startswith("claude is not logged in with a claude.ai subscription")


def test_unavailable_when_not_installed(tmp_path):
    assert provider(tmp_path).unavailable_reason() == "claude is not installed or not on PATH"


def test_status_commands_get_tollfree_config_dir_and_no_api_key(fake_bin, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-must-not-leak")
    rec = tmp_path / "status-env"
    fake_bin.write("claude", f"env > {rec}\n" + AUTH_OK)
    claude = provider(tmp_path)
    assert claude.login_state() == "subscription"
    assert claude.version() == "2.1.335 (Claude Code)"
    env = rec.read_text()
    assert f"CLAUDE_CONFIG_DIR={tmp_path / 'state' / 'claude'}" in env
    assert "must-not-leak" not in env
