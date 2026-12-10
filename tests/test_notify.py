"""Pushover notification, against a local fake endpoint. The real Pushover API is never called."""

import json
import logging
import socket
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tollfree import notify

USER = "u-fake-user-key-not-a-secret"
TOKEN = "t-fake-app-token-not-a-secret"
KEYS = {"PUSHOVER_USER": USER, "PUSHOVER_TOKEN": TOKEN}


class FakePushover:
    """Records each POST body as a form dict and answers with a fixed status and JSON body."""

    def __init__(self, status=200, body=None):
        self.status = status
        self.body = body if body is not None else {"status": 1, "request": "fake"}
        self.posts: list[dict[str, list[str]]] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                fake.posts.append({"content_type": [self.headers["Content-Type"]], **urllib.parse.parse_qs(raw.decode())})
                out = json.dumps(fake.body).encode()
                self.send_response(fake.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/1/messages.json"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake():
    servers = []

    def start(**kwargs):
        servers.append(FakePushover(**kwargs))
        return servers[-1]

    yield start
    for server in servers:
        server.stop()


def keys_absent(caplog):
    return USER not in caplog.text and TOKEN not in caplog.text


def test_sends_expected_form_fields(fake, caplog):
    pushover = fake()
    caplog.set_level(logging.INFO, "tollfree.notify")
    summary = "claude/haiku-5-5 max_tokens: stop_reason end_turn, expected max_tokens"
    assert notify.send_failure(summary, url=pushover.url, environ=KEYS) is True
    [post] = pushover.posts
    assert post == {
        "content_type": ["application/x-www-form-urlencoded"],
        "token": [TOKEN],
        "user": [USER],
        "title": ["tollfree smoke failed"],
        "message": [summary],
    }
    assert "Pushover notification sent" in caplog.text
    assert keys_absent(caplog)


def test_payload_carries_only_the_summary(fake):
    # The smoke runner builds the summary from model ids, check names and reasons; send_failure adds nothing else.
    pushover = fake()
    notify.send_failure("codex/test-model image: HTTP 502 provider_error", url=pushover.url, environ=KEYS)
    [post] = pushover.posts
    assert set(post) == {"content_type", "token", "user", "title", "message"}
    assert post["message"] == ["codex/test-model image: HTTP 502 provider_error"]


def test_long_summary_is_cut_to_pushover_limit(fake):
    pushover = fake()
    assert notify.send_failure("x" * 5000, url=pushover.url, environ=KEYS)
    assert len(pushover.posts[0]["message"][0]) == notify.MAX_MESSAGE_CHARS


@pytest.mark.parametrize("environ, missing", [
    ({}, "PUSHOVER_USER and PUSHOVER_TOKEN"),
    ({"PUSHOVER_USER": USER}, "PUSHOVER_TOKEN"),
    ({"PUSHOVER_TOKEN": TOKEN, "PUSHOVER_USER": "  "}, "PUSHOVER_USER"),
])
def test_missing_keys_logged_and_not_sent(fake, caplog, environ, missing):
    pushover = fake()
    assert notify.send_failure("anything", url=pushover.url, environ=environ) is False
    assert pushover.posts == []
    assert f"Pushover notification not sent: {missing} not set" in caplog.text
    assert keys_absent(caplog)


def test_rejected_by_pushover_is_logged_without_keys(fake, caplog):
    # An error that echoes the key back must not put it in the log.
    pushover = fake(status=400, body={"status": 0, "errors": [f"application token {TOKEN} is invalid"]})
    assert notify.send_failure("anything", url=pushover.url, environ=KEYS) is False
    assert len(pushover.posts) == 1
    assert "Pushover notification not sent: HTTP 400 application token <token> is invalid" in caplog.text
    assert keys_absent(caplog)


def test_200_without_status_1_is_not_sent(fake, caplog):
    pushover = fake(body={"status": 0})
    assert notify.send_failure("anything", url=pushover.url, environ=KEYS) is False
    assert "unexpected response" in caplog.text


def test_unreachable_endpoint_is_handled(caplog):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()  # nothing listens here now
    url = f"http://127.0.0.1:{port}/1/messages.json"
    assert notify.send_failure("anything", url=url, environ=KEYS, timeout_s=2) is False
    assert "Pushover notification not sent:" in caplog.text
    assert keys_absent(caplog)


def test_timeout_is_handled(caplog):
    # A listener that accepts and never answers.
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    try:
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/1/messages.json"
        assert notify.send_failure("anything", url=url, environ=KEYS, timeout_s=0.3) is False
    finally:
        sock.close()
    assert "Pushover notification not sent:" in caplog.text
