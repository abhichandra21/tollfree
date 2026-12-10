"""agy provider against a fake `agy` that replays output recorded from agy 1.5.27 on the host.

Each recording in tests/fixtures/agy/1.5.27 is <name>.stdout, .stderr and .exit, with the argv it
ran (.argv, temp folder shown as <tmp>), its stdin (<name>.ndjson), its time and the cleanup output.
"""

import asyncio
import base64
import itertools
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from tests.helpers import API_KEY
from tests.test_process import assert_gone
from tollfree.api import check_result, parse_anthropic, parse_openai
from tollfree.app import create_app
from tollfree.config import parse_config
from tollfree.errors import TollfreeError
from tollfree.providers.agy import AgyProvider, parse_agy_usage, quota_group

pytestmark = pytest.mark.anyio

FIXTURES = Path(__file__).parent / "fixtures" / "agy" / "1.5.27"
SCHEMA = json.loads((FIXTURES / "schema_src.json").read_text())
NATIVE = "gemini-4-hydrogen-low"
# Test registry: an agy model as configured after verification.
MODELS = {
    "agy/gemini-4-hydrogen-low": {
        "provider": "agy", "native": NATIVE, "max_tokens": "hint", "thinking": ["low"],
        "default_thinking": "low", "json_schema": True, "images": True,
    },
}
CONFIG = parse_config({"api_key_file": "unused", "models": MODELS})
ALLOWED_ENV = {"PATH", "HOME", "LANG", "TZ"}
# What /bin/sh adds to its own environment before `env` prints it.
SHELL_ENV = {"PWD", "SHLVL", "_", "OLDPWD"}


class FakeAgy:
    """A fake `agy`: `conversations clean` is logged, `usage` replays a recording, anything else is a
    print-mode run that records argv, stdin, env, cwd and the temp folder, then replays `fixture`."""

    def __init__(self, fake_bin, tmp_path, fixture: str | None = None, *, stdout: str | None = None,
                 stderr: str = "", exit_code: int = 0, hang: bool = False, usage: str = "usage"):
        self.dir = tmp_path / "rec"
        self.dir.mkdir()
        if fixture is not None:
            out, err = FIXTURES / f"{fixture}.stdout", FIXTURES / f"{fixture}.stderr"
            exit_code = int((FIXTURES / f"{fixture}.exit").read_text())
        else:
            out, err = self.dir / "out", self.dir / "err"
            out.write_text(stdout or "")
            err.write_text(stderr)
        tail = "sleep 30 &\necho $! > {d}/child\nwhile true; do sleep 1; done\n" if hang else ""
        fake_bin.write("agy", (
            'if [ "$1" = conversations ]; then printf "%s\\n" "$*" >> {d}/clean; exit 0; fi\n'
            'if [ "$1" = usage ]; then cat {f}/{u}.stdout; cat {f}/{u}.stderr >&2; exit $(cat {f}/{u}.exit); fi\n'
            'printf "%s\\n" "$@" > {d}/argv\n'
            "cat > {d}/stdin\n"
            "env > {d}/env\n"
            "pwd > {d}/cwd\n"
            "ls -ld . | cut -c1-10 > {d}/mode\n"
            "ls > {d}/files\n"
            "cp img_* schema.json {d}/ 2>/dev/null\n"
            "echo $$ > {d}/pid\n"
            "cat {out}\n"
            "cat {err} >&2\n"
            + tail +
            "exit {code}\n"
        ).format(d=self.dir, f=FIXTURES, u=usage, out=out, err=err, code=exit_code))

    def argv(self):
        return (self.dir / "argv").read_text().splitlines()

    def pairs(self):
        argv = self.argv()
        return dict(itertools.pairwise(argv))

    def prompt(self):
        message = json.loads((self.dir / "stdin").read_text())
        assert message["event"] == "user" and message["message"]["role"] == "user"
        return message["message"]["content"]

    def env(self):
        return dict(line.split("=", 1) for line in (self.dir / "env").read_text().splitlines() if "=" in line)

    def cleaned(self):
        path = self.dir / "clean"
        return path.read_text().splitlines() if path.exists() else []


def request(content="Reply with the single word pong.", api="anthropic", timeout_s=None, **fields):
    config = CONFIG
    if timeout_s is not None:
        models = {k: dict(v, timeout_s=timeout_s) for k, v in MODELS.items()}
        config = parse_config({"api_key_file": "unused", "models": models})
    body = {"model": "agy/gemini-4-hydrogen-low", "max_tokens": 300, "messages": [{"role": "user", "content": content}]}
    body.update(fields)
    if api == "openai":
        return parse_openai(body, config.models, "req_test")
    return parse_anthropic(body, {}, config.models, "req_test")


def recorded_id(fixture):
    for line in reversed((FIXTURES / f"{fixture}.stdout").read_text().splitlines()):
        if line.startswith("{"):
            return json.loads(line)["result"]["conversation_id"]


# ---------------------------------------------------------------- recorded replies


async def test_plain_reply(fake_bin, tmp_path, monkeypatch):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "must-not-leak")
    # Recorded with the provider's final argv and prompt format. The prompt starts with "/usage" to
    # show --disable-slash-commands: agy sent it to the model as text instead of answering /usage.
    fake = FakeAgy(fake_bin, tmp_path, "slash_disabled")
    result = await AgyProvider().run(request("/usage Reply with the single word pong."))
    assert (result.text, result.native_model, result.stop) == ("pong", NATIVE, "end_turn")
    assert (result.input_tokens, result.output_tokens) == (9887, 30)

    argv = fake.argv()
    pairs = fake.pairs()
    assert pairs["--input-format"] == pairs["--output-format"] == "stream-json"
    assert pairs["--model"] == NATIVE
    assert pairs["--print-timeout"] == "585s"  # the 600 s agy default deadline minus the margin
    assert "--sandbox" in argv and "--disable-slash-commands" in argv
    for flag in ("-p", "--print", "--effort", "--json-schema", "--dangerously-skip-permissions"):
        assert flag not in argv
    assert not any("pong" in arg for arg in argv)  # the prompt goes in on stdin, never as an argument
    assert fake.prompt() == "/usage Reply with the single word pong.\n\nDo not use any tool or file."
    assert fake.prompt() == json.loads((FIXTURES / "slash.ndjson").read_text())["message"]["content"]
    assert fake.cleaned() == [f"conversations clean -y {recorded_id('slash_disabled')}"]


async def test_env_is_the_allowlist(fake_bin, tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "must-not-leak")
    monkeypatch.setenv("LANG", "C.UTF-8")
    monkeypatch.setenv("TZ", "America/Chicago")
    fake = FakeAgy(fake_bin, tmp_path, "plain_stdin")
    await AgyProvider().run(request())
    env = fake.env()
    assert set(env) - SHELL_ENV == ALLOWED_ENV
    assert env["HOME"] == os.environ["HOME"] and env["PATH"] == os.environ["PATH"]


async def test_temp_folder_and_cleanup(fake_bin, tmp_path):
    fake = FakeAgy(fake_bin, tmp_path, "plain_stdin")
    await AgyProvider().run(request())
    work = Path((fake.dir / "cwd").read_text().strip())
    assert (fake.dir / "mode").read_text().strip() == "drwx------"
    assert Path(fake.pairs()["--add-dir"]).resolve() == work.resolve()
    assert not work.exists()  # deleted after the run
    assert fake.cleaned() == [f"conversations clean -y {recorded_id('plain_stdin')}"]


async def test_system_prompt_is_prepended(fake_bin, tmp_path):
    fake = FakeAgy(fake_bin, tmp_path, "system")
    result = await AgyProvider().run(request("What color is a ripe banana?",
                                             system="Answer only in French, in one lowercase word."))
    assert result.text == "jaune"
    assert fake.prompt() == json.loads((FIXTURES / "system.ndjson").read_text())["message"]["content"]
    assert not any("French" in arg for arg in fake.argv())
    assert fake.cleaned() == [f"conversations clean -y {recorded_id('system')}"]


async def test_image_request(fake_bin, tmp_path):
    data = b"\xff\xd8\xff\xe0fake-jpeg"  # the recorded run used a 64x64 red JPEG
    content = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(data).decode()}},
        {"type": "text", "text": "What single color fills this image? One word."},
    ]
    fake = FakeAgy(fake_bin, tmp_path, "image")
    result = await AgyProvider().run(request(content))
    assert result.text == "Red"
    assert result.input_tokens == 13242 + 7896  # input plus cache reads
    assert (fake.dir / "files").read_text().split() == ["img_01.jpg"]
    assert (fake.dir / "img_01.jpg").read_bytes() == data
    work = fake.pairs()["--add-dir"]
    recorded = json.loads((FIXTURES / "image.ndjson").read_text())["message"]["content"]
    assert fake.prompt() == recorded.replace("@WORK@", work)
    assert "Do not use any other tool or file." in fake.prompt()


async def test_image_names_follow_media_type(fake_bin, tmp_path):
    png = base64.b64encode(b"\x89PNG fake").decode()
    content = [
        {"type": "text", "text": "Compare."},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}},
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": png}},
    ]
    fake = FakeAgy(fake_bin, tmp_path, "plain_stdin")
    await AgyProvider().run(request(content))
    assert (fake.dir / "files").read_text().split() == ["img_01.png", "img_02.jpg"]
    prompt = fake.prompt()
    assert prompt.startswith("Compare.\n\n[image img_01.png]\n\n[image img_02.jpg]\n\nThe images")
    assert "named img_01.png, img_02.jpg." in prompt


async def test_json_schema_reply(fake_bin, tmp_path):
    fake = FakeAgy(fake_bin, tmp_path, "schema")
    req = request("Is a dolphin a mammal? Keep reason under ten words.",
                  output_config={"format": {"type": "json_schema", "schema": SCHEMA}})
    result = check_result(req, await AgyProvider().run(req))
    # The recorded `response` holds prose and then the JSON; structured_output is the JSON alone.
    assert json.loads(result.text) == {"mammal": True, "reason": "Yes. They breathe air, give live birth, and nurse young."}
    assert json.loads((fake.dir / "schema.json").read_text()) == SCHEMA
    assert Path(fake.pairs()["--json-schema"]).name == "schema.json"
    assert fake.prompt() == json.loads((FIXTURES / "schema.ndjson").read_text())["message"]["content"]


async def test_repeated_json_reply_is_collapsed_by_the_api_layer(fake_bin, tmp_path):
    """agy can repeat the JSON reply. api.check_result keeps one exact copy, so the provider does not."""
    lines = (FIXTURES / "schema.stdout").read_text().splitlines()
    event = json.loads(lines[-1])
    reply = json.dumps(event["result"].pop("structured_output"))
    event["result"]["response"] = f"{reply}\n{reply}\n"
    FakeAgy(fake_bin, tmp_path, stdout="\n".join([*lines[:-1], json.dumps(event)]) + "\n")
    req = request("q", output_config={"format": {"type": "json_schema", "schema": SCHEMA}})
    raw = await AgyProvider().run(req)
    assert raw.text == f"{reply}\n{reply}"
    assert check_result(req, raw).text == reply


async def test_schema_root_must_be_an_object(fake_bin, tmp_path):
    fake = FakeAgy(fake_bin, tmp_path, "schema")
    with pytest.raises(TollfreeError) as err:
        await AgyProvider().run(request(response_format={"type": "json_schema", "json_schema": {"schema": {"type": "array"}}},
                                        api="openai", messages=[{"role": "user", "content": "q"}]))
    assert err.value.type == "unsupported"
    assert err.value.field == "response_format.json_schema.schema"
    assert not (fake.dir / "argv").exists()  # agy never ran


async def test_no_read_idle_limit(fake_bin, tmp_path, monkeypatch):
    """agy can be silent for minutes mid-turn, so only the deadline applies."""
    from tollfree import process
    calls = []
    real_run = process.run

    async def spy(argv, **kwargs):
        calls.append(kwargs)
        return await real_run(argv, **kwargs)

    monkeypatch.setattr(process, "run", spy)
    FakeAgy(fake_bin, tmp_path, "plain_stdin")
    await AgyProvider().run(request())
    assert calls[0]["idle_timeout_s"] is None
    assert calls[0]["timeout_s"] == 600


async def test_effort_is_never_passed(fake_bin, tmp_path):
    fake = FakeAgy(fake_bin, tmp_path, "plain_stdin")
    await AgyProvider().run(request(output_config={"effort": "low"}))
    assert "--effort" not in fake.argv()


async def test_through_app_max_tokens_is_a_hint(fake_bin, tmp_path):
    FakeAgy(fake_bin, tmp_path, "plain_stdin")
    app = create_app(CONFIG, API_KEY, {"agy": AgyProvider()})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        response = await client.post("/v1/chat/completions", headers={"authorization": f"Bearer {API_KEY}"}, json={
            "model": "agy/gemini-4-hydrogen-low", "max_tokens": 5, "messages": [{"role": "user", "content": "ping"}]})
    assert response.status_code == 200
    assert response.headers["tollfree-ignored"] == "max_tokens"
    assert response.headers["tollfree-native-model"] == NATIVE
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "pong"
    assert body["choices"][0]["finish_reason"] == "stop"


# ---------------------------------------------------------------- failures


async def test_print_timeout_is_timeout(fake_bin, tmp_path):
    """Recorded with --print-timeout 1s: status SUCCESS, finished_reason print_timeout, exit 0."""
    fake = FakeAgy(fake_bin, tmp_path, "print_timeout")
    with pytest.raises(TollfreeError) as err:
        await AgyProvider().run(request())
    assert err.value.type == "timeout"
    assert fake.cleaned() == [f"conversations clean -y {recorded_id('print_timeout')}"]


async def test_unknown_model_is_unsupported(fake_bin, tmp_path):
    fake = FakeAgy(fake_bin, tmp_path, "unknown_model")
    with pytest.raises(TollfreeError) as err:
        await AgyProvider().run(request())
    assert err.value.type == "unsupported"
    assert err.value.field == "model"
    assert "gemini-nope-low" in err.value.message and "Available models" not in err.value.message
    assert fake.cleaned() == []  # agy made no conversation


async def test_logged_out(fake_bin, tmp_path):
    """Recorded with HOME set to an empty folder."""
    fake = FakeAgy(fake_bin, tmp_path, "logged_out")
    with pytest.raises(TollfreeError) as err:
        await AgyProvider().run(request())
    assert err.value.type == "logged_out"
    assert err.value.extra == {"provider": "agy"}
    assert fake.cleaned() == []


async def test_error_status_is_provider_error_and_still_cleaned(fake_bin, tmp_path):
    """Recorded by sending agy a stdin line that is not JSON: status ERROR, finished_reason error."""
    fake = FakeAgy(fake_bin, tmp_path, "probe_streamjson_bad")
    with pytest.raises(TollfreeError) as err:
        await AgyProvider().run(request())
    assert err.value.type == "provider_error"
    assert "failed to decode stream input" in err.value.message
    assert fake.cleaned() == [f"conversations clean -y {recorded_id('probe_streamjson_bad')}"]


# Error results below are DERIVED from the recorded result event (same fields, other values):
# agy 1.5.27 was not seen out of quota or unavailable. Re-record when seen.
@pytest.mark.parametrize("agy_status, error_type", [
    ("RESOURCE_EXHAUSTED", "plan_limit"),
    ("UNAVAILABLE", "upstream_unavailable"),
    ("UNAUTHENTICATED", "logged_out"),
    ("INTERNAL", "provider_error"),
])
async def test_agy_error_status_maps_to_section_9(fake_bin, tmp_path, agy_status, error_type):
    result = {"conversation_id": "c-1", "status": "ERROR", "response": "", "error": "something went wrong",
              "num_turns": 1, "usage": {}, "finished_reason": "error"}
    stderr = "AGY_ERROR: " + json.dumps({"short_error": "x", "status": agy_status, "retryable": False}) + "\n"
    FakeAgy(fake_bin, tmp_path, stdout=json.dumps({"event": "result", "result": result}) + "\n", stderr=stderr, exit_code=1)
    with pytest.raises(TollfreeError) as err:
        await AgyProvider().run(request())
    assert err.value.type == error_type


async def test_crash_is_provider_error(fake_bin, tmp_path):
    FakeAgy(fake_bin, tmp_path, stdout="", stderr="panic: runtime error\nSegmentation fault\n", exit_code=139)
    with pytest.raises(TollfreeError) as err:
        await AgyProvider().run(request())
    assert err.value.type == "provider_error"
    assert "139" in err.value.message
    assert err.value.extra["stderr"] == "panic: runtime error\nSegmentation fault"
    assert "pong" not in err.value.message + err.value.extra["stderr"]


async def test_garbage_is_provider_error(fake_bin, tmp_path):
    FakeAgy(fake_bin, tmp_path, stdout="not json at all\n{broken\n", stderr="boom\n")
    with pytest.raises(TollfreeError) as err:
        await AgyProvider().run(request())
    assert err.value.type == "provider_error"
    assert err.value.extra["stderr"] == "boom"


async def test_success_without_init_is_provider_error(fake_bin, tmp_path):
    lines = [ln for ln in (FIXTURES / "plain_stdin.stdout").read_text().splitlines() if '"event":"init"' not in ln]
    FakeAgy(fake_bin, tmp_path, stdout="\n".join(lines) + "\n")
    with pytest.raises(TollfreeError) as err:
        await AgyProvider().run(request())
    assert err.value.type == "provider_error"
    assert "which model" in err.value.message


async def test_deadline_kills_agy_and_still_cleans(fake_bin, tmp_path):
    """agy hangs after its init event: tollfree's own deadline kills the group, then cleans by id."""
    init = (FIXTURES / "plain_stdin.stdout").read_text().splitlines()[0]
    fake = FakeAgy(fake_bin, tmp_path, stdout=init + "\n", hang=True)
    with pytest.raises(TollfreeError) as err:
        await AgyProvider().run(request(timeout_s=1))
    assert err.value.type == "timeout"
    assert fake.pairs()["--print-timeout"] == "1s"
    assert_gone(int((fake.dir / "pid").read_text()))
    assert_gone(int((fake.dir / "child").read_text()))
    assert fake.cleaned() == [f"conversations clean -y {recorded_id('plain_stdin')}"]


async def test_cancel_kills_agy_and_still_cleans(fake_bin, tmp_path):
    init = (FIXTURES / "plain_stdin.stdout").read_text().splitlines()[0]
    fake = FakeAgy(fake_bin, tmp_path, stdout=init + "\n", hang=True)
    task = asyncio.create_task(AgyProvider().run(request()))
    for _ in range(200):
        if (fake.dir / "child").exists():
            break
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.2)  # let the init line reach the reader
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert_gone(int((fake.dir / "pid").read_text()))
    assert fake.cleaned() == [f"conversations clean -y {recorded_id('plain_stdin')}"]


async def test_not_installed_is_provider_missing():
    provider = AgyProvider()
    assert provider.unavailable_reason() == "agy is not installed or not on PATH"
    with pytest.raises(TollfreeError) as err:
        await provider.run(request())
    assert err.value.type == "provider_missing"


async def test_unavailable_reason_checks_login(fake_bin, tmp_path, monkeypatch):
    FakeAgy(fake_bin, tmp_path, "plain_stdin")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert "not logged in" in AgyProvider().unavailable_reason()
    token = tmp_path / "home" / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
    token.parent.mkdir(parents=True)
    token.touch()
    assert AgyProvider().unavailable_reason() is None


# ---------------------------------------------------------------- usage


def test_parse_agy_usage():
    windows = parse_agy_usage((FIXTURES / "usage.stdout").read_text())
    by_key = {(w.group, w.window): w for w in windows}
    assert sorted(by_key) == [("Claude and GPT models", "5h"), ("Claude and GPT models", "weekly"),
                              ("Gemini Models", "5h"), ("Gemini Models", "weekly")]
    weekly = by_key[("Gemini Models", "weekly")]
    assert weekly.percent_used == pytest.approx(15.79, abs=0.01)  # remaining_fraction 0.8421
    assert weekly.resets_at == datetime(2026, 12, 12, 23, 43, 30, tzinfo=UTC)
    assert "Gemini 4 Hydrogen" in weekly.models and "Orchestrator (Argon)" in weekly.models
    unused = by_key[("Claude and GPT models", "5h")]
    assert (unused.percent_used, unused.resets_at) == (0.0, None)
    assert unused.models == ("Claude Opus 5.5", "Claude Sonnet 5.5")


def test_parse_agy_usage_rejects_output_without_groups():
    with pytest.raises(ValueError):
        parse_agy_usage(json.dumps({"status": "SUCCESS", "response": ""}))


@pytest.mark.parametrize("native, group", [
    ("gemini-4-hydrogen-low", "Gemini Models"),
    ("gemini-4-neon-xhigh", "Gemini Models"),
    ("gemini-pro-orchestrator-argon", "Gemini Models"),
    ("claude-sonnet-5-5-medium", "Claude and GPT models"),
    ("no-such-model", None),
])
def test_quota_group(native, group):
    windows = parse_agy_usage((FIXTURES / "usage.stdout").read_text())
    assert quota_group(windows, (FIXTURES / "models.stdout").read_text(), native) == group


async def test_read_usage(fake_bin, tmp_path):
    FakeAgy(fake_bin, tmp_path, "plain_stdin")
    windows = await AgyProvider().read_usage()
    assert len(windows) == 4


async def test_read_usage_logged_out(fake_bin, tmp_path):
    FakeAgy(fake_bin, tmp_path, "plain_stdin", usage="usage_logged_out")
    with pytest.raises(TollfreeError) as err:
        await AgyProvider().read_usage()
    assert err.value.type == "logged_out"
