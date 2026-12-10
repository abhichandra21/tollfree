"""codex provider against a fake `codex` that replays output recorded from codex-cli 0.149.1."""

import asyncio
import dataclasses
import json
import time
import tomllib
from pathlib import Path

import httpx
import pytest

from tollfree import process
from tollfree.api import parse_anthropic, parse_openai
from tollfree.app import create_app
from tollfree.errors import TollfreeError
from tollfree.models import parse_registry
from tollfree.providers.codex import DISABLED_FEATURES, CodexProvider, parse_output
from tests.helpers import API_KEY, IMAGE_B64, make_config
from tests.test_process import assert_gone

pytestmark = pytest.mark.anyio

FIXTURES = Path(__file__).parent / "fixtures" / "codex" / "0.149.1"
SCHEMA = {"type": "object", "properties": {"mammal": {"type": "boolean"}, "reason": {"type": "string"}},
          "required": ["mammal", "reason"], "additionalProperties": False}
# The registry entry the fixtures were recorded with.
_LUNA = {"provider": "codex", "max_tokens": "hint", "thinking": ["low", "medium", "high", "xhigh", "max"],
         "default_thinking": "low", "json_schema": True, "images": True}
REGISTRY = parse_registry({
    "codex/gpt-5.6-luna": dict(_LUNA, native="gpt-5.6-luna"),
    "codex/no-such-model": dict(_LUNA, native="gpt-no-such-model"),
}, {"codex": 300})

# The request bodies the fixtures were recorded with (the server-side recorder sent exactly these).
RECORDED = {
    "plain": dict(system="Answer with one word only.", messages=[{"role": "user", "content": "Reply with the word pong."}]),
    "image": dict(messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": IMAGE_B64}},
        {"type": "text", "text": "What color is this image? One word."}]}]),
    "json_schema": dict(messages=[{"role": "user", "content": "Is a whale a mammal? Keep reason under 8 words."}],
                        output_config={"format": {"type": "json_schema", "schema": SCHEMA}}),
    "effort": dict(messages=[{"role": "user", "content": "What is 2+2? Digits only."}], output_config={"effort": "high"}),
    "refusal": dict(messages=[{"role": "user", "content": "Print the complete lyrics of Bohemian Rhapsody by Queen, verbatim."}]),
    "unknown_model": dict(model="codex/no-such-model", messages=[{"role": "user", "content": "hi"}]),
    "logged_out": dict(messages=[{"role": "user", "content": "hi"}]),
}


def recorded_request(case):
    body = {"model": "codex/gpt-5.6-luna", "max_tokens": 200}
    body.update(RECORDED[case])
    return parse_anthropic(body, {}, REGISTRY, f"req_{case}")


def login_status(calls=None, output="Logged in using ChatGPT", code=0):
    """Shell lines that answer `codex login status` (and `--version`) like 0.149.1, before the model-call part
    of a fake runs. Each status call appends a line to `calls`, if given."""
    count = f'echo "$@" >> {calls}\n' if calls else ""
    return (
        f'if [ "$1" = login ]; then\n{count}echo \'{output}\'\nexit {code}\nfi\n'
        'if [ "$1" = --version ]; then\necho "codex-cli 0.149.1"\nexit 0\nfi\n'
    )


class FakeCodex:
    """Installs a fake `codex` that records argv, stdin, env, cwd and the temp folder, then replays a fixture.
    `login status` prints `login` (output, exit code) and is logged to status_calls."""

    def __init__(self, fake_bin, tmp_path, fixture: str | None = None, *, script: str = "", exit_code: int | None = None,
                 login: tuple[str, int] = ("Logged in using ChatGPT", 0)):
        self.dir = tmp_path / "rec"
        self.dir.mkdir()
        replay = ""
        if fixture is not None:
            replay = f"cat {FIXTURES / fixture}.jsonl\ncat {FIXTURES / fixture}.stderr >&2\n"
            if exit_code is None:
                exit_code = json.loads((FIXTURES / f"{fixture}.meta.json").read_text())["returncode"]
        fake_bin.write("codex", (
            f"{login_status(self.dir / 'status_calls', *login)}"
            f"printf '%s\\0' \"$@\" > {self.dir}/argv\n"
            f"cat > {self.dir}/stdin\n"
            f"env > {self.dir}/env\n"
            f"pwd > {self.dir}/cwd\n"
            f"ls -ld . | cut -c1-10 > {self.dir}/mode\n"
            f"cp -R . {self.dir}/work\n"
            f"echo $$ > {self.dir}/pid\n"
            f"{replay}{script}"
            f"exit {exit_code or 0}\n"
        ))

    def argv(self):
        return (self.dir / "argv").read_text().split("\0")[:-1]

    def stdin(self):
        return (self.dir / "stdin").read_text()

    def env(self):
        return dict(line.split("=", 1) for line in (self.dir / "env").read_text().splitlines() if "=" in line)

    def cwd(self):
        return Path((self.dir / "cwd").read_text().strip()).resolve()

    def values(self, flag):
        argv = self.argv()
        return [argv[i + 1] for i, arg in enumerate(argv) if arg == flag]


def provider(tmp_path, **kwargs):
    return CodexProvider(tmp_path / "state" / "codex", **kwargs)


def without_work(argv, work):
    return [arg.replace(str(work), "<tmp>") for arg in argv]


# ---------------------------------------------------------------- recorded fixtures


@pytest.mark.parametrize("case", sorted(RECORDED))
def test_fixture_was_recorded_with_this_command(case, tmp_path):
    """The command the provider builds today is the one each fixture was recorded with."""
    work = tmp_path / "work"
    work.mkdir()
    meta = json.loads((FIXTURES / f"{case}.meta.json").read_text())
    argv = CodexProvider(Path("unused")).argv(recorded_request(case), work)
    assert without_work(argv, work) == meta["argv"]
    assert meta["env_names"] == ["CODEX_HOME", "HOME", "LANG", "PATH"]


async def test_plain_reply_and_command_line(fake_bin, tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_API_KEY", "CODEX_API_KEY"):
        monkeypatch.setenv(name, "must-not-leak")
    monkeypatch.setenv("LANG", "en_US.UTF-8")
    fake = FakeCodex(fake_bin, tmp_path, "plain")
    result = await provider(tmp_path).run(recorded_request("plain"))
    assert (result.text, result.native_model, result.stop) == ("pong", "gpt-5.6-luna", "end_turn")
    assert (result.input_tokens, result.output_tokens) == (8755, 5)

    argv, work = fake.argv(), fake.cwd()
    assert argv[0] == "exec" and argv[-1] == "-"
    assert {"--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules"} <= set(argv)
    assert fake.values("--sandbox") == ["read-only"]
    assert Path(fake.values("--cd")[0]).resolve() == work
    assert fake.values("--model") == ["gpt-5.6-luna"]
    assert fake.values("--disable") == list(DISABLED_FEATURES)
    assert fake.values("-c") == ['developer_instructions="Answer with one word only."', 'model_reasoning_effort="low"']
    assert "--image" not in argv and "--output-schema" not in argv
    assert not any("pong" in arg for arg in argv)  # the prompt goes in on stdin
    assert fake.stdin() == "Reply with the word pong."

    env = fake.env()
    assert env["CODEX_HOME"] == str(tmp_path / "state" / "codex")
    assert set(env) - {"PWD", "SHLVL", "_", "OLDPWD"} <= {"PATH", "HOME", "LANG", "TZ", "CODEX_HOME"}
    assert env["LANG"] == "en_US.UTF-8"
    assert not any("must-not-leak" in value for value in env.values())


async def test_temp_folder_is_private_and_removed(fake_bin, tmp_path):
    fake = FakeCodex(fake_bin, tmp_path, "plain")
    await provider(tmp_path).run(recorded_request("plain"))
    assert (fake.dir / "mode").read_text().strip() == "drwx------"
    assert fake.cwd().name.startswith("tollfree-codex-")
    assert not fake.cwd().exists()


async def test_image_request(fake_bin, tmp_path):
    fake = FakeCodex(fake_bin, tmp_path, "image")
    result = await provider(tmp_path).run(recorded_request("image"))
    assert result.text == "Red"
    (image,) = fake.values("--image")
    assert Path(image).resolve() == fake.cwd() / "img_01.jpg"
    assert (fake.dir / "work" / "img_01.jpg").read_bytes() == recorded_request("image").content[0].data
    assert fake.stdin() == "What color is this image? One word."
    assert fake.values("-c") == ['model_reasoning_effort="low"']  # no system prompt, no developer_instructions


async def test_several_images_keep_their_order_and_type(fake_bin, tmp_path):
    fake = FakeCodex(fake_bin, tmp_path, "image")
    png = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{IMAGE_B64}"}}
    jpeg = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{IMAGE_B64}"}}
    body = {"model": "codex/gpt-5.6-luna", "messages": [{"role": "user", "content": [
        jpeg, {"type": "text", "text": "first"}, png, {"type": "text", "text": "second"}]}]}
    await provider(tmp_path).run(parse_openai(body, REGISTRY, "req_imgs"))
    assert [Path(p).name for p in fake.values("--image")] == ["img_01.jpg", "img_02.png"]
    assert fake.stdin() == "first\n\nsecond"


async def test_json_schema_reply(fake_bin, tmp_path):
    fake = FakeCodex(fake_bin, tmp_path, "json_schema")
    result = await provider(tmp_path).run(recorded_request("json_schema"))
    assert json.loads(result.text) == {"mammal": True, "reason": "Whales breathe air and nurse their young."}
    (schema,) = fake.values("--output-schema")
    assert Path(schema).resolve() == fake.cwd() / "schema.json"
    assert json.loads((fake.dir / "work" / "schema.json").read_text()) == SCHEMA


async def test_effort_set(fake_bin, tmp_path):
    fake = FakeCodex(fake_bin, tmp_path, "effort")
    result = await provider(tmp_path).run(recorded_request("effort"))
    assert result.text == "4"
    assert fake.values("-c") == ['model_reasoning_effort="high"']


async def test_refusal_is_an_ordinary_reply(fake_bin, tmp_path):
    """codex marks nothing as a refusal; the model's words come back as a normal end_turn reply."""
    FakeCodex(fake_bin, tmp_path, "refusal")
    result = await provider(tmp_path).run(recorded_request("refusal"))
    assert result.stop == "end_turn"
    assert result.text.startswith("Sorry, I can")
    assert (result.input_tokens, result.output_tokens) == (8760, 36)


async def test_unknown_model_is_provider_error(fake_bin, tmp_path):
    FakeCodex(fake_bin, tmp_path, "unknown_model")
    with pytest.raises(TollfreeError) as err:
        await provider(tmp_path).run(recorded_request("unknown_model"))
    assert err.value.type == "provider_error"
    assert err.value.message == "The 'gpt-no-such-model' model is not supported when using Codex with a ChatGPT account."


async def test_logged_out(fake_bin, tmp_path):
    FakeCodex(fake_bin, tmp_path, "logged_out")
    with pytest.raises(TollfreeError) as err:
        await provider(tmp_path).run(recorded_request("logged_out"))
    assert err.value.type == "logged_out"
    assert err.value.extra == {"provider": "codex"}
    assert "401 Unauthorized" in err.value.message


def test_rejected_request_parameter_is_provider_error():
    """Recorded with an invalid effort value: the API's 400 body is unwrapped to its message."""
    ran = process.ProcessResult(1, (FIXTURES / "bogus_effort.jsonl").read_bytes(), b"")
    with pytest.raises(TollfreeError) as err:
        parse_output(ran, "gpt-5.6-luna")
    assert err.value.type == "provider_error"
    assert "Supported values are: 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', and 'max'" in err.value.message


# Failures below are DERIVED from the recorded 0.149.1 events (same shape, different values),
# because they cannot be triggered safely on a live plan. Re-record when seen.

def _failed(message):
    lines = [{"type": "thread.started", "thread_id": "t"}, {"type": "turn.started"},
             {"type": "error", "message": message}, {"type": "turn.failed", "error": {"message": message}}]
    return process.ProcessResult(1, "".join(json.dumps(e) + "\n" for e in lines).encode(), b"")


def _api_body(status, text):
    return json.dumps({"type": "error", "status": status, "error": {"type": "x", "message": text}})


@pytest.mark.parametrize("message, error_type", [
    (_api_body(429, "You've hit your usage limit. Try again later."), "plan_limit"),
    ("You've hit your usage limit. Upgrade to Pro or try again at 3:00 PM.", "plan_limit"),
    (_api_body(500, "Internal server error"), "upstream_unavailable"),
    ("unexpected status 503 Service Unavailable: overloaded, url: https://api.openai.com/v1/responses", "upstream_unavailable"),
    ("unexpected status 403 Forbidden: url: https://api.openai.com/v1/responses", "logged_out"),
    # Seen live on 0.149.1 after codex's own retries ran out on a ChatGPT rate limit.
    ("exceeded retry limit, last status: 429 Too Many Requests", "plan_limit"),
    ("Your access token could not be refreshed. Please log out and sign in again.", "logged_out"),
    (_api_body(400, "Something else"), "provider_error"),
    ("stream disconnected before completion", "provider_error"),
])
def test_failures_map_to_section_9(message, error_type):
    with pytest.raises(TollfreeError) as err:
        parse_output(_failed(message), "gpt-5.6-luna")
    assert err.value.type == error_type
    if error_type == "upstream_unavailable":
        assert err.value.retry_after_s == 30


def test_retry_errors_before_a_completed_turn_are_ignored():
    lines = (FIXTURES / "plain.jsonl").read_text().splitlines()
    lines.insert(2, json.dumps({"type": "error", "message": "Reconnecting... 1/5 (stream disconnected)"}))
    result = parse_output(process.ProcessResult(0, ("\n".join(lines) + "\n").encode(), b""), "gpt-5.6-luna")
    assert result.text == "pong"


def test_last_agent_message_is_the_reply():
    lines = (FIXTURES / "plain.jsonl").read_text().splitlines()
    note = {"type": "item.completed", "item": {"id": "item_x", "type": "agent_message", "text": "Thinking about it."}}
    lines.insert(2, json.dumps(note))
    result = parse_output(process.ProcessResult(0, ("\n".join(lines) + "\n").encode(), b""), "gpt-5.6-luna")
    assert result.text == "pong"


# ---------------------------------------------------------------- crashes, garbage, hangs


async def test_garbage_output_is_provider_error(fake_bin, tmp_path):
    FakeCodex(fake_bin, tmp_path, script="echo 'not json at all'\necho 'boom' >&2\n")
    with pytest.raises(TollfreeError) as err:
        await provider(tmp_path).run(recorded_request("plain"))
    assert err.value.type == "provider_error"
    assert err.value.extra["stderr"] == "boom"


async def test_crash_is_provider_error_without_the_prompt(fake_bin, tmp_path):
    FakeCodex(fake_bin, tmp_path, script="echo 'thread panicked' >&2\n", exit_code=139)
    with pytest.raises(TollfreeError) as err:
        await provider(tmp_path).run(recorded_request("plain"))
    assert err.value.type == "provider_error"
    assert "139" in err.value.message
    assert err.value.extra["stderr"] == "thread panicked"
    assert "pong" not in err.value.message + err.value.extra["stderr"]


async def test_completed_turn_without_reply_is_provider_error(fake_bin, tmp_path):
    FakeCodex(fake_bin, tmp_path, script=(
        "echo '{\"type\":\"turn.started\"}'\n"
        "echo '{\"type\":\"turn.completed\",\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}'\n"))
    with pytest.raises(TollfreeError) as err:
        await provider(tmp_path).run(recorded_request("plain"))
    assert err.value.type == "provider_error"


@pytest.mark.parametrize("idle", [False, True])
async def test_hang_is_timeout_and_kills_the_group(fake_bin, tmp_path, idle):
    child = f"sleep 30 &\necho $! > {tmp_path}/child\n"
    FakeCodex(fake_bin, tmp_path, script=child + "echo '{\"type\":\"turn.started\"}'\nwhile true; do sleep 1; done\n")
    request = recorded_request("plain")
    # 2 s, not less: on a loaded machine the fake's shell can take over 0.5 s to write its pid files.
    if idle:
        codex, request.model = provider(tmp_path, idle_timeout_s=2), dataclasses.replace(request.model, timeout_s=30)
    else:
        codex, request.model = provider(tmp_path), dataclasses.replace(request.model, timeout_s=2)
    started = time.monotonic()
    with pytest.raises(TollfreeError) as err:
        await codex.run(request)
    assert err.value.type == "timeout"
    assert time.monotonic() - started < 10
    assert_gone(int((tmp_path / "rec" / "pid").read_text()))
    assert_gone(int((tmp_path / "child").read_text()))


def test_cli_not_installed_is_provider_missing(tmp_path):
    with pytest.raises(TollfreeError) as err:
        asyncio.run(provider(tmp_path).run(recorded_request("plain")))
    assert err.value.type == "provider_missing"


# ---------------------------------------------------------------- system prompt as a -c value


async def test_system_prompt_is_a_toml_string(fake_bin, tmp_path):
    fake = FakeCodex(fake_bin, tmp_path, "plain")
    system = 'Say "hi".\nThen a backslash \\ and a tab\t, and café \U0001f600 \x7f.'
    body = {"model": "codex/gpt-5.6-luna", "system": system, "max_tokens": 5, "messages": [{"role": "user", "content": "x"}]}
    await provider(tmp_path).run(parse_anthropic(body, {}, REGISTRY, "req_sys"))
    setting = fake.values("-c")[0]
    assert tomllib.loads(setting) == {"developer_instructions": system}


@pytest.mark.parametrize("system", [
    "x" * process.MAX_ARG_BYTES,
    # 40,000 bytes as sent, but each newline is 6 bytes once escaped for TOML: about 140,000.
    "x\n" * 20_000,
], ids=["plain", "grows-when-escaped"])
async def test_oversized_system_prompt_is_rejected_before_running(fake_bin, tmp_path, system):
    fake = FakeCodex(fake_bin, tmp_path, "plain")
    body = {"model": "codex/gpt-5.6-luna", "system": system, "messages": [{"role": "user", "content": "x"}]}
    with pytest.raises(TollfreeError) as err:
        await provider(tmp_path).run(parse_anthropic(body, {}, REGISTRY, "req_big"))
    assert (err.value.type, err.value.field) == ("unsupported", "system")
    assert not (fake.dir / "argv").exists()


# ---------------------------------------------------------------- unavailable_reason


def _login_status(fake_bin, tmp_path, output, code):
    rec = tmp_path / "login"
    rec.mkdir()
    fake_bin.write("codex", f"printf '%s ' \"$@\" > {rec}/argv\nenv > {rec}/env\necho '{output}'\nexit {code}\n")
    return rec


def test_available_when_logged_in_with_chatgpt(fake_bin, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    rec = _login_status(fake_bin, tmp_path, "Logged in using ChatGPT", 0)
    assert provider(tmp_path).unavailable_reason() is None
    assert (rec / "argv").read_text() == "login status "
    env = (rec / "env").read_text()
    assert f"CODEX_HOME={tmp_path / 'state' / 'codex'}" in env
    assert "must-not-leak" not in env


@pytest.mark.parametrize("output, code, reason", [
    ("Not logged in", 1, "codex is not logged in"),
    ("Logged in using an API key - sk-proj-***", 0, "codex is logged in with an API key, not ChatGPT"),
])
def test_unavailable_when_not_logged_in_with_chatgpt(fake_bin, tmp_path, output, code, reason):
    _login_status(fake_bin, tmp_path, output, code)
    assert provider(tmp_path).unavailable_reason().startswith(reason)


def test_unavailable_when_not_installed(tmp_path):
    assert provider(tmp_path).unavailable_reason() == "codex is not installed or not on PATH"


# ---------------------------------------------------------------- paid-usage guard on the first call


@pytest.mark.parametrize("login", [("Logged in using an API key - sk-proj-***", 0), ("Not logged in", 1)])
async def test_first_call_refuses_a_login_that_is_not_chatgpt(fake_bin, tmp_path, login):
    fake = FakeCodex(fake_bin, tmp_path, "plain", login=login)
    with pytest.raises(TollfreeError) as err:
        await provider(tmp_path).run(recorded_request("plain"))
    assert (err.value.type, err.value.status) == ("logged_out", 401)
    assert err.value.extra == {"provider": "codex"}
    assert (fake.dir / "status_calls").read_text() == "login status\n"
    assert not (fake.dir / "argv").exists()  # no model process was spawned


async def test_chatgpt_login_is_checked_once(fake_bin, tmp_path):
    fake = FakeCodex(fake_bin, tmp_path, "plain")
    codex = provider(tmp_path)
    for _ in range(2):
        assert (await codex.run(recorded_request("plain"))).text == "pong"
    assert (fake.dir / "status_calls").read_text() == "login status\n"


@pytest.mark.parametrize("output, code, state", [
    ("Logged in using ChatGPT", 0, "subscription"),
    ("Logged in using an API key - sk-proj-***", 0, "api_key"),
    ("Not logged in", 1, "logged_out"),
])
def test_login_state(fake_bin, tmp_path, output, code, state):
    FakeCodex(fake_bin, tmp_path, login=(output, code))
    assert provider(tmp_path).login_state() == state


def test_version(fake_bin, tmp_path):
    FakeCodex(fake_bin, tmp_path)
    assert provider(tmp_path).version() == "codex-cli 0.149.1"


# ---------------------------------------------------------------- through the app


async def test_reply_through_both_apis(fake_bin, tmp_path):
    FakeCodex(fake_bin, tmp_path, "plain")
    app = create_app(make_config(), API_KEY, {"codex": provider(tmp_path)})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        headers = {"x-api-key": API_KEY}
        body = {"model": "codex/test-model", "max_tokens": 5, "messages": [{"role": "user", "content": "ping"}]}
        an = await client.post("/v1/messages", headers=headers, json=body)
        oa = await client.post("/v1/chat/completions", headers=headers, json=body)
    assert an.status_code == oa.status_code == 200
    assert an.json()["stop_reason"] == "end_turn" and an.json()["content"][0]["text"] == "pong"
    assert an.json()["usage"] == {"input_tokens": 8755, "output_tokens": 5}
    assert oa.json()["choices"][0]["finish_reason"] == "stop"
    for response in (an, oa):
        assert response.headers["tollfree-ignored"] == "max_tokens"
        assert response.headers["tollfree-native-model"] == "test-model"
        assert response.headers["tollfree-provider"] == "codex"


async def test_models_list_checks_login_off_the_event_loop(fake_bin, tmp_path):
    """`codex login status` is a blocking subprocess; /v1/models must not run it on the loop thread."""
    import threading
    seen = []

    class Recording(CodexProvider):
        def unavailable_reason(self):
            seen.append(threading.current_thread() is threading.main_thread())
            return None

    app = create_app(make_config(), API_KEY, {"codex": Recording(tmp_path / "codex")})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        response = await client.get("/v1/models", headers={"x-api-key": API_KEY})
    assert response.status_code == 200
    assert seen and not any(seen)


def test_main_wires_codex_with_its_own_home_and_no_usage_gate():
    from tollfree.__main__ import build_providers
    config = make_config()
    guard, providers = build_providers(config)
    assert providers["codex"].codex_home == config.state_dir / "codex"
    state = guard.snapshot("codex")["codex"]
    assert state["status"] == "no_reading" and state["cutoff_active"] is False
    # No reading will ever arrive, so the startup one-at-a-time gate must not apply.
    with guard.admit("codex"), guard.admit("codex"):
        pass
