"""The live smoke runner, offline: real tollfree app on a loopback port with a stub provider.

Notifications go to a recorder; the real Pushover API is never called.
"""

import socket
import threading
import time

import pytest
import uvicorn
import yaml

from tollfree import notify, smoke
from tollfree.api import ImagePart, Result
from tollfree.app import create_app
from tollfree.config import parse_config
from tollfree.errors import TollfreeError
from tests.helpers import API_KEY, MODELS

CLAUDE, CODEX = "claude/haiku-5-5", "codex/test-model"
CHECKS = ["text", "image", "json_schema", "max_tokens", "openai_text"]
PROMPTS = ["Reply with exactly: pong", "What single color", "Is a cat a mammal?", "Count from 1 to 200"]
REPLY = "reply-text-that-must-not-leak"


def check_of(request) -> str:
    if any(isinstance(part, ImagePart) for part in request.content):
        return "image"
    if request.json_schema is not None:
        return "json_schema"
    if request.api == "openai":
        return "openai_text"
    if request.content[-1].text.startswith("Count from"):
        return "max_tokens"
    return "text"


class SmokeStub:
    """Answers each smoke check correctly unless `overrides[(model id, check)]` says otherwise."""

    def __init__(self, overrides=None):
        self.overrides = overrides or {}
        self.requests = []

    async def run(self, request):
        check = check_of(request)
        self.requests.append((request.model.id, check, request))
        override = self.overrides.get((request.model.id, check))
        if isinstance(override, TollfreeError):
            raise override
        if override is not None:
            return override
        native = request.model.native
        # Claude counts its upstream requests; a truncated call may make 2.
        upstream = (2 if check == "max_tokens" else 1) if request.model.provider == "claude" else None
        if check == "json_schema":
            return Result('{"mammal": true}', native, "end_turn", 10, 3, upstream)
        if check == "max_tokens" and request.max_tokens is not None:
            return Result(REPLY, native, "max_tokens", 10, 5, upstream)
        return Result(REPLY, native, "end_turn", 10, 2, upstream)


class Server:
    def __init__(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        self.provider = SmokeStub()
        self.unavailable: dict[str, str] = {}
        self.strip_headers: set[str] = set()
        config = parse_config({"listen": f"127.0.0.1:{self.port}", "api_key_file": "unused", "models": MODELS})
        inner = create_app(config, API_KEY, {name: _Proxy(self, name) for name in ("claude", "codex", "agy")})

        async def app(scope, receive, send):
            async def filtered(message):
                if message["type"] == "http.response.start" and self.strip_headers:
                    headers = [(k, v) for k, v in message["headers"] if k.decode().lower() not in self.strip_headers]
                    message = {**message, "headers": headers}
                await send(message)

            await inner(scope, receive, filtered)

        self.server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [sock]}, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 5
        while not self.server.started:
            assert time.monotonic() < deadline, "uvicorn did not start"
            time.sleep(0.01)

    def stop(self):
        self.server.should_exit = True
        self.thread.join(5)


class _Proxy:
    def __init__(self, server, name):
        self.server, self.name = server, name

    async def run(self, request):
        return await self.server.provider.run(request)

    def unavailable_reason(self):
        return self.server.unavailable.get(self.name)


@pytest.fixture(scope="module")
def server():
    srv = Server()
    yield srv
    srv.stop()


@pytest.fixture
def srv(server):
    server.provider = SmokeStub()
    server.unavailable = {}
    server.strip_headers = set()
    return server


@pytest.fixture(autouse=True)
def notified(monkeypatch):
    """Record notifications instead of sending them; and make sure no real keys are in reach."""
    monkeypatch.delenv("PUSHOVER_USER", raising=False)
    monkeypatch.delenv("PUSHOVER_TOKEN", raising=False)
    calls = []

    def record(summary):
        calls.append(summary)
        return True

    monkeypatch.setattr(notify, "send_failure", record)
    return calls


def write_config(tmp_path, port, key=API_KEY):
    key_file = tmp_path / "api-key"
    key_file.write_text(key + "\n")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"listen": f"127.0.0.1:{port}", "api_key_file": str(key_file), "models": MODELS}))
    return str(path)


def run_smoke(capsys, config_path, *models):
    argv = ["--config", config_path]
    for model in models or (CLAUDE, CODEX):
        argv += ["--model", model]
    code = smoke.main(argv)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith(("PASS ", "FAIL "))]
    return code, lines


def verdicts(lines):
    """{(model, check): "PASS" | "FAIL"} from output lines."""
    out = {}
    for line in lines:
        verdict, model, rest = line.split(" ", 2)
        out[(model, rest.split(":", 1)[0])] = verdict
    return out


# ---------------------------------------------------------------- all passing


def test_all_checks_pass(srv, tmp_path, capsys, notified):
    code, lines = run_smoke(capsys, write_config(tmp_path, srv.port))
    assert code == 0
    assert [line.split(" - ")[0] for line in lines] == [
        "PASS claude/haiku-5-5 text: end_turn with a reply",
        "PASS claude/haiku-5-5 image: end_turn with a reply",
        "PASS claude/haiku-5-5 json_schema: reply matches the schema",
        "PASS claude/haiku-5-5 max_tokens: stop_reason max_tokens",
        "PASS claude/haiku-5-5 openai_text: finish_reason stop with a reply",
        "PASS codex/test-model text: end_turn with a reply",
        "PASS codex/test-model image: end_turn with a reply",
        "PASS codex/test-model json_schema: reply matches the schema",
        "PASS codex/test-model max_tokens: tollfree-ignored lists max_tokens",
        "PASS codex/test-model openai_text: finish_reason stop with a reply",
    ]
    assert notified == []


def test_pass_lines_carry_elapsed_time_and_no_reply_text(srv, tmp_path, capsys):
    smoke.main(["--config", write_config(tmp_path, srv.port), "--model", CLAUDE])
    out = capsys.readouterr().out
    assert REPLY not in out
    assert all(line.split(" - ")[-1].endswith(" s") for line in out.splitlines() if line.startswith("PASS"))


def test_requests_reach_the_provider_as_section_14_says(srv, tmp_path, capsys):
    run_smoke(capsys, write_config(tmp_path, srv.port))
    sent = {(model, check): request for model, check, request in srv.provider.requests}
    assert set(sent) == {(m, c) for m in (CLAUDE, CODEX) for c in CHECKS}
    # Claude gets the real limit; Codex has no output limit, so tollfree drops it and says so.
    assert sent[(CLAUDE, "max_tokens")].max_tokens == 5
    assert sent[(CODEX, "max_tokens")].max_tokens is None
    assert "max_tokens" in sent[(CODEX, "max_tokens")].ignored
    [image] = [p for p in sent[(CLAUDE, "image")].content if isinstance(p, ImagePart)]
    assert image.media_type == "image/jpeg"
    assert image.data[:2] == b"\xff\xd8" and image.data[-2:] == b"\xff\xd9"  # a whole JPEG, SOI to EOI
    assert sent[(CLAUDE, "json_schema")].json_schema == smoke.SCHEMA
    assert sent[(CLAUDE, "openai_text")].api == "openai"
    assert {sent[(CLAUDE, c)].api for c in CHECKS if c != "openai_text"} == {"anthropic"}


# ---------------------------------------------------------------- each check failing on its own


@pytest.mark.parametrize("model, check, override, reason", [
    (CLAUDE, "text", Result("", "claude-haiku-5-5", "end_turn"), "empty reply"),
    (CODEX, "text", TollfreeError("logged_out", "codex is logged out"), "HTTP 401 logged_out"),
    (CLAUDE, "image", TollfreeError("provider_error", "crashed"), "HTTP 502 provider_error"),
    (CLAUDE, "json_schema", Result('{"mammal": "yes"}', "claude-haiku-5-5", "end_turn"), "HTTP 502 schema_mismatch"),
    (CODEX, "json_schema", Result("not json", "test-model", "end_turn"), "HTTP 502 schema_mismatch"),
    (CLAUDE, "max_tokens", Result(REPLY, "claude-haiku-5-5", "end_turn"), "stop_reason end_turn, expected max_tokens"),
    (CLAUDE, "openai_text", Result(REPLY, "claude-haiku-5-5", "refusal"), "finish_reason content_filter, expected stop"),
    (CODEX, "openai_text", Result(REPLY, "other-model", "end_turn"), "HTTP 502 model_mismatch"),
])
def test_one_check_fails(srv, tmp_path, capsys, notified, model, check, override, reason):
    srv.provider = SmokeStub({(model, check): override})
    code, lines = run_smoke(capsys, write_config(tmp_path, srv.port))
    assert code == 1
    failed = [line for line in lines if line.startswith("FAIL")]
    assert len(failed) == 1
    assert failed[0].startswith(f"FAIL {model} {check}: {reason}")
    assert sum(v == "PASS" for v in verdicts(lines).values()) == 9
    assert notified == [f"{model} {check}: {reason}"]


def test_missing_tollfree_ignored_header_fails_codex_max_tokens_only(srv, tmp_path, capsys, notified):
    srv.strip_headers = {"tollfree-ignored"}
    code, lines = run_smoke(capsys, write_config(tmp_path, srv.port))
    assert code == 1
    assert [line.split(" - ")[0] for line in lines if line.startswith("FAIL")] == [
        f"FAIL {CODEX} max_tokens: tollfree-ignored header does not list max_tokens",
    ]
    assert notified == [f"{CODEX} max_tokens: tollfree-ignored header does not list max_tokens"]


@pytest.mark.parametrize("check, upstream, reason", [
    ("text", 2, "2 upstream requests, expected exactly 1"),
    ("openai_text", None, "no tollfree-upstream-requests header"),
    ("max_tokens", 3, "3 upstream requests, expected at most 2"),
    ("json_schema", 3, "3 upstream requests, expected at most 2"),
])
def test_claude_upstream_request_count_is_checked(srv, tmp_path, capsys, notified, check, upstream, reason):
    stop = "max_tokens" if check == "max_tokens" else "end_turn"
    text = '{"mammal": true}' if check == "json_schema" else REPLY
    srv.provider = SmokeStub({(CLAUDE, check): Result(text, "claude-haiku-5-5", stop, 10, 2, upstream)})
    code, lines = run_smoke(capsys, write_config(tmp_path, srv.port))
    assert code == 1
    assert [line.split(" - ")[0] for line in lines if line.startswith("FAIL")] == [f"FAIL {CLAUDE} {check}: {reason}"]
    assert notified == [f"{CLAUDE} {check}: {reason}"]


def test_claude_json_schema_may_take_the_structured_output_nudge(srv, tmp_path, capsys, notified):
    """A schema reply first written as text gets the CLI's nudge and a second model request."""
    srv.provider = SmokeStub({(CLAUDE, "json_schema"): Result('{"mammal": true}', "claude-haiku-5-5", "end_turn", 10, 3, 2)})
    code, lines = run_smoke(capsys, write_config(tmp_path, srv.port))
    assert code == 0
    assert verdicts(lines)[(CLAUDE, "json_schema")] == "PASS"
    assert notified == []


def test_several_failures_are_one_notification(srv, tmp_path, capsys, notified):
    srv.provider = SmokeStub({
        (CLAUDE, "max_tokens"): Result(REPLY, "claude-haiku-5-5", "end_turn"),
        (CODEX, "image"): TollfreeError("timeout", "ran past its deadline"),
    })
    code, _ = run_smoke(capsys, write_config(tmp_path, srv.port))
    assert code == 1
    assert notified == [
        f"{CLAUDE} max_tokens: stop_reason end_turn, expected max_tokens\n{CODEX} image: HTTP 504 timeout",
    ]


def test_notification_never_carries_prompt_or_reply_text(srv, tmp_path, capsys, notified):
    srv.provider = SmokeStub({
        (m, c): TollfreeError("provider_error", f"stderr mentions {REPLY}") for m in (CLAUDE, CODEX) for c in CHECKS
    })
    code, _ = run_smoke(capsys, write_config(tmp_path, srv.port))
    assert code == 1
    [summary] = notified
    assert summary.count("\n") == 9
    for text in (REPLY, *PROMPTS, "mammal", "pong"):
        assert text not in summary


def test_client_side_schema_check():
    # tollfree validates structured replies itself; the smoke runner checks again, without quoting the reply.
    model = parse_config({"api_key_file": "unused", "models": MODELS}).models[CLAUDE]

    def reply(text):
        return smoke.Reply(200, {}, {"stop_reason": "end_turn", "content": [{"type": "text", "text": text}]})

    assert smoke._verify_json(model, reply('{"mammal": false}')) == (None, "reply matches the schema")
    assert smoke._verify_json(model, reply('{"mammal": "secret"}'))[0] == "reply does not match the schema at mammal"
    assert smoke._verify_json(model, reply("secret"))[0] == "reply is not valid JSON"


# ---------------------------------------------------------------- preflight and setup failures


def test_tollfree_not_running(tmp_path, capsys, notified):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    code, lines = run_smoke(capsys, write_config(tmp_path, port))
    assert code == 1
    assert len(lines) == 1 and lines[0].startswith("FAIL tollfree reachable: no response from tollfree")
    assert notified == ["tollfree reachable: no response from tollfree"]


def test_wrong_api_key(srv, tmp_path, capsys, notified):
    code, lines = run_smoke(capsys, write_config(tmp_path, srv.port, key="wrong-key"))
    assert code == 1
    assert len(lines) == 1 and lines[0].startswith("FAIL tollfree reachable: HTTP 401 unauthorized")
    assert srv.provider.requests == []
    assert notified == ["tollfree reachable: HTTP 401 unauthorized"]


def test_model_not_in_registry_fails_and_others_still_run(srv, tmp_path, capsys, notified):
    code, lines = run_smoke(capsys, write_config(tmp_path, srv.port), "claude/not-a-model", CLAUDE)
    assert code == 1
    assert lines[0] == "FAIL claude/not-a-model available: not in the model registry"
    assert [v for (m, _), v in verdicts(lines).items() if m == CLAUDE] == ["PASS"] * 5
    assert notified == ["claude/not-a-model available: not in the model registry"]


def test_unavailable_provider_is_not_called(srv, tmp_path, capsys, notified):
    srv.unavailable = {"codex": "codex is logged out"}
    code, lines = run_smoke(capsys, write_config(tmp_path, srv.port))
    assert code == 1
    assert lines[0] == f"FAIL {CODEX} available: unavailable - codex is logged out"
    assert {m for m, _, _ in srv.provider.requests} == {CLAUDE}
    assert notified == [f"{CODEX} available: unavailable"]


def test_config_error_fails_and_notifies(tmp_path, capsys, notified):
    code, lines = run_smoke(capsys, str(tmp_path / "missing.yaml"))
    assert code == 1
    assert len(lines) == 1 and lines[0].startswith("FAIL tollfree config: cannot load the config")
    assert notified == ["tollfree config: cannot load the config"]


def test_exit_is_nonzero_when_notification_fails(srv, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(notify, "send_failure", lambda summary: False)
    srv.provider = SmokeStub({(CLAUDE, "text"): Result("", "claude-haiku-5-5", "end_turn")})
    code, _ = run_smoke(capsys, write_config(tmp_path, srv.port))
    assert code == 1
