import os
import shutil
from datetime import datetime

import httpx
import pytest

from tollfree.app import create_app
from tollfree.errors import TollfreeError
from tollfree.guard import Guard
from tollfree.providers.claude import ClaudeProvider
from tollfree.providers.codex import CodexProvider
from tests.helpers import API_KEY, StubProvider, make_config
from tests.test_claude import AUTH_OK, _status, auth_status
from tests.test_codex import login_status


@pytest.mark.anyio
async def test_health_stub_reports_every_provider_with_section_13_fields():
    transport = httpx.ASGITransport(app=create_app(make_config(), API_KEY))
    async with httpx.AsyncClient(transport=transport, base_url="http://tollfree") as client:
        response = await client.get("/health", headers={"x-api-key": API_KEY})
    assert response.status_code == 200
    providers = response.json()["providers"]
    assert set(providers) == {"claude", "codex", "agy"}
    for state in providers.values():
        assert set(state) == {"installed", "login", "last_success_at", "last_error", "usage", "queue"}
        assert state["login"] == "unknown"


def test_harness_path_reaches_only_fakes(fake_bin):
    assert os.environ["PATH"] == fake_bin.path
    for name in ("claude", "codex", "agy"):
        assert shutil.which(name) is None
    fake_bin.write("claude", "echo fake\n")
    assert shutil.which("claude") == str(fake_bin.dir / "claude")


# ---------------------------------------------------------------- per-provider fields


def _providers(tmp_path):
    guard = Guard()
    guard.add_scope("claude", provider="claude", stop_at_percent=80)
    return guard, {
        "claude": ClaudeProvider(tmp_path / "claude", guard),
        "codex": CodexProvider(tmp_path / "codex"),
    }


async def _health(app):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://tollfree") as client:
        response = await client.get("/health", headers={"x-api-key": API_KEY})
    assert response.status_code == 200
    return response.json()["providers"]


@pytest.mark.anyio
async def test_health_reports_installed_cli_and_subscription_login(fake_bin, tmp_path):
    fake_bin.write("claude", AUTH_OK + "exit 99\n")
    fake_bin.write("codex", login_status() + "exit 99\n")
    guard, providers = _providers(tmp_path)
    health = await _health(create_app(make_config(), API_KEY, providers, guard))
    assert health["claude"]["installed"] == {"found": True, "version": "2.1.335 (Claude Code)"}
    assert health["codex"]["installed"] == {"found": True, "version": "codex-cli 0.149.1"}
    assert health["claude"]["login"] == health["codex"]["login"] == "subscription"
    # agy is not registered: placeholders, and agy is never run.
    assert health["agy"] == {"installed": None, "login": "unknown", "last_success_at": None, "last_error": None,
                             "usage": None, "queue": health["agy"]["queue"]}


@pytest.mark.anyio
async def test_health_reports_missing_cli(tmp_path):
    guard, providers = _providers(tmp_path)
    health = await _health(create_app(make_config(), API_KEY, providers, guard))
    for name in ("claude", "codex"):
        assert health[name]["installed"] == {"found": False, "version": None}
        assert health[name]["login"] == "unknown"


@pytest.mark.anyio
@pytest.mark.parametrize("claude_edits, codex_login, state", [
    ({"authMethod": "api_key"}, ("Logged in using an API key - sk-proj-***", 0), "api_key"),
    ({"loggedIn": False}, ("Not logged in", 1), "logged_out"),
])
async def test_health_reports_each_login_state(fake_bin, tmp_path, claude_edits, codex_login, state):
    fake_bin.write("claude", auth_status(_status(tmp_path, **claude_edits)) + "exit 99\n")
    fake_bin.write("codex", login_status(None, *codex_login) + "exit 99\n")
    guard, providers = _providers(tmp_path)
    health = await _health(create_app(make_config(), API_KEY, providers, guard))
    assert health["claude"]["login"] == health["codex"]["login"] == state


@pytest.mark.anyio
async def test_health_reports_unknown_login_when_status_is_unreadable(fake_bin, tmp_path):
    fake_bin.write("claude", "echo 'Something went wrong'\nexit 1\n")
    guard, providers = _providers(tmp_path)
    health = await _health(create_app(make_config(), API_KEY, providers, guard))
    assert health["claude"]["installed"] == {"found": True, "version": None}
    assert health["claude"]["login"] == "unknown"


@pytest.mark.anyio
async def test_health_records_last_success_and_last_error():
    claude, codex = StubProvider(), StubProvider(error=TollfreeError("plan_limit", "used up"))
    app = create_app(make_config(), API_KEY, {"claude": claude, "codex": codex})
    headers = {"x-api-key": API_KEY}

    def body(model):
        return {"model": model, "messages": [{"role": "user", "content": "hi"}]}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://tollfree") as client:
        before = (await client.get("/health", headers=headers)).json()["providers"]
        assert (await client.post("/v1/messages", headers=headers, json=body("claude/haiku-5-5"))).status_code == 200
        assert (await client.post("/v1/messages", headers=headers, json=body("codex/test-model"))).status_code == 429
        assert (await client.post("/v1/messages", headers=headers, json=body("agy/text-only"))).status_code == 503
        after = (await client.get("/health", headers=headers)).json()["providers"]
        claude.error = TollfreeError("timeout", "too slow")
        await client.post("/v1/messages", headers=headers, json=body("claude/haiku-5-5"))
        last = (await client.get("/health", headers=headers)).json()["providers"]

    for name in ("claude", "codex"):
        assert before[name]["last_success_at"] is None and before[name]["last_error"] is None
    assert datetime.fromisoformat(after["claude"]["last_success_at"]).tzinfo is not None
    assert after["claude"]["last_error"] is None
    assert after["codex"]["last_success_at"] is None
    assert after["codex"]["last_error"]["type"] == "plan_limit"
    assert datetime.fromisoformat(after["codex"]["last_error"]["at"]).tzinfo is not None
    assert after["agy"]["last_error"] is None  # not registered, so not recorded
    assert last["claude"]["last_error"]["type"] == "timeout"
    assert last["claude"]["last_success_at"] == after["claude"]["last_success_at"]
