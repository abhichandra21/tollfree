"""The official anthropic and openai SDKs against tollfree, offline, with a stub provider.

These are the exact call shapes Threshold and Streamline make (streamline#175, threshold#13).
The server is real uvicorn on a random loopback port, so the SDKs' own HTTP stack, headers,
retry logic and error parsing are exercised. Step 10 reruns these with real providers.
"""

import socket
import threading
import time

import anthropic
import openai
import pytest
import uvicorn

from tollfree.api import Result
from tollfree.app import create_app
from tollfree.errors import ERRORS, TollfreeError
from tests.helpers import API_KEY, IMAGE_B64, StubProvider, make_config

SCHEMA = {
    "type": "object",
    "properties": {"is_house": {"type": "boolean"}, "notes": {"type": "string"}},
    "required": ["is_house", "notes"],
    "additionalProperties": False,
}


class Server:
    def __init__(self):
        self.provider = StubProvider()
        self.seen = 0  # HTTP requests that reached the server
        inner = create_app(make_config(), API_KEY, {"claude": self, "codex": self, "agy": self})

        async def counting(scope, receive, send):
            if scope["type"] == "http":
                self.seen += 1
            await inner(scope, receive, send)

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(counting, log_level="warning", lifespan="off"))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [sock]}, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 5
        while not self.server.started:
            assert time.monotonic() < deadline, "uvicorn did not start"
            time.sleep(0.01)

    # Provider interface, delegating to whatever stub the test installed.
    async def run(self, request):
        return await self.provider.run(request)

    def unavailable_reason(self):
        return None

    def stop(self):
        self.server.should_exit = True
        self.thread.join(5)


@pytest.fixture(scope="module")
def server():
    srv = Server()
    yield srv
    srv.stop()


@pytest.fixture
def srv(server):
    server.provider = StubProvider()
    server.seen = 0
    return server


def anthropic_client(srv, **kwargs):
    return anthropic.Anthropic(api_key=API_KEY, base_url=f"http://127.0.0.1:{srv.port}", **kwargs)


def openai_client(srv, **kwargs):
    return openai.OpenAI(api_key=API_KEY, base_url=f"http://127.0.0.1:{srv.port}/v1", **kwargs)


def threshold_messages(images=16):
    blocks = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": IMAGE_B64}}
        for _ in range(images)
    ]
    return [{"role": "user", "content": [*blocks, {"type": "text", "text": "Is this listing a house?"}]}]


# ---------------------------------------------------------------- Threshold


def test_threshold_haiku_images_and_schema(srv):
    srv.provider = StubProvider(Result('{"is_house": true, "notes": "brick"}', "claude-haiku-5-5", "end_turn", 900, 40))
    message = anthropic_client(srv).messages.create(
        model="claude/haiku-5-5",
        max_tokens=2000,
        messages=threshold_messages(16),
        thinking={"type": "disabled"},
        output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
    )
    assert message.model == "claude-haiku-5-5"
    assert message.stop_reason == "end_turn"
    assert message.content[0].text == '{"is_house": true, "notes": "brick"}'
    assert (message.usage.input_tokens, message.usage.output_tokens) == (900, 40)
    request = srv.provider.requests[0]
    assert sum(1 for part in request.content if hasattr(part, "media_type")) == 16
    assert (request.thinking, request.max_tokens, request.json_schema) == (None, 2000, SCHEMA)


def test_threshold_sonnet_beta_between_tools_effort_high(srv):
    srv.provider = StubProvider(Result('{"is_house": false, "notes": "condo"}', "claude-sonnet-5-5", "end_turn", 900, 40))
    raw = anthropic_client(srv).beta.messages.with_raw_response.create(
        model="claude/sonnet-5-5",
        max_tokens=4000,
        messages=threshold_messages(16),
        thinking={"type": "between_tools"},
        output_config={"format": {"type": "json_schema", "schema": SCHEMA}, "effort": "high"},
        betas=["server-side-fallback-2026-07-01"],
    )
    message = raw.parse()
    assert message.stop_reason == "end_turn"
    assert message.content[0].text == '{"is_house": false, "notes": "condo"}'
    ignored = raw.headers["tollfree-ignored"].split(", ")
    assert {"anthropic-beta", "anthropic-version", "thinking"} <= set(ignored)
    request = srv.provider.requests[0]
    assert (request.thinking, request.effort) == (None, "high")


def test_threshold_sonnet_with_fallbacks_rejected(srv):
    with pytest.raises(anthropic.BadRequestError) as err:
        anthropic_client(srv).beta.messages.create(
            model="claude/sonnet-5-5",
            max_tokens=4000,
            messages=threshold_messages(1),
            thinking={"type": "between_tools"},
            output_config={"format": {"type": "json_schema", "schema": SCHEMA}, "effort": "high"},
            betas=["server-side-fallback-2026-07-01"],
            extra_body={"fallbacks": "default"},
        )
    assert err.value.type == "unsupported"
    assert "fallbacks" in err.value.message
    assert srv.seen == 1
    assert srv.provider.requests == []


# ---------------------------------------------------------------- Streamline


@pytest.mark.parametrize("stop, finish", [("end_turn", "stop"), ("max_tokens", "length")])
def test_streamline_openai_chat(srv, stop, finish):
    srv.provider = StubProvider(Result("a short answer", "claude-haiku-5-5", stop, 50, 300))
    completion = openai_client(srv).chat.completions.create(
        model="claude/haiku-5-5",
        max_tokens=300,
        messages=[{"role": "user", "content": "Summarise these titles."}],
    )
    choice = completion.choices[0]
    assert choice.finish_reason == finish
    assert choice.message.content == "a short answer"
    assert completion.model == "claude-haiku-5-5"
    assert (completion.usage.prompt_tokens, completion.usage.completion_tokens) == (50, 300)
    assert srv.provider.requests[0].max_tokens == 300


def test_streamline_anthropic_path(srv):
    srv.provider = StubProvider(Result("profile text", "claude-sonnet-5-5", "max_tokens", 5000, 26000))
    # Without an explicit timeout the SDK refuses, client-side, a non-streaming call whose
    # max_tokens implies more than 10 minutes (about 21k tokens). A client must set one.
    message = anthropic_client(srv, timeout=600).messages.create(
        model="claude/sonnet-5-5",
        max_tokens=26000,
        system="You build taste profiles.",
        messages=[{"role": "user", "content": "200 titles..."}],
        thinking={"type": "between_tools"},
        output_config={"effort": "high"},
    )
    assert message.stop_reason == "max_tokens"
    assert srv.provider.requests[0].system == "You build taste profiles."


# ---------------------------------------------------------------- refusals


def test_refusal_parses_in_both_sdks(srv):
    srv.provider = StubProvider(Result("I can't help with that.", "claude-haiku-5-5", "refusal", 5, 6))
    message = anthropic_client(srv).messages.create(
        model="claude/haiku-5-5", max_tokens=100, messages=[{"role": "user", "content": "x"}]
    )
    assert message.stop_reason == "refusal"
    completion = openai_client(srv).chat.completions.create(
        model="claude/haiku-5-5", max_tokens=100, messages=[{"role": "user", "content": "x"}]
    )
    assert completion.choices[0].finish_reason == "content_filter"
    assert completion.choices[0].message.refusal == "I can't help with that."
    assert completion.choices[0].message.content is None


# ---------------------------------------------------------------- errors and retries

NO_RETRY = [t for t, (_, retry) in ERRORS.items() if not retry and t not in ("unauthorized", "unsupported")]
RETRY = [t for t, (_, retry) in ERRORS.items() if retry]


def error_for(error_type):
    return TollfreeError(error_type, f"{error_type} happened", retry_after_s=0 if error_type in ("busy", "upstream_unavailable", "plan_limit", "usage_reserve") else None)


@pytest.mark.parametrize("error_type", NO_RETRY)
def test_no_retry_errors_are_not_retried_by_either_sdk(srv, error_type):
    srv.provider = StubProvider(error=error_for(error_type))
    with pytest.raises(anthropic.APIStatusError) as err:
        anthropic_client(srv, max_retries=2).messages.create(
            model="claude/haiku-5-5", max_tokens=10, messages=[{"role": "user", "content": "x"}]
        )
    assert err.value.status_code == ERRORS[error_type][0]
    assert err.value.type == error_type
    assert srv.seen == 1

    srv.seen = 0
    with pytest.raises(openai.APIStatusError) as err:
        openai_client(srv, max_retries=2).chat.completions.create(
            model="claude/haiku-5-5", max_tokens=10, messages=[{"role": "user", "content": "x"}]
        )
    assert err.value.status_code == ERRORS[error_type][0]
    assert err.value.type == error_type
    assert srv.seen == 1


@pytest.mark.parametrize("error_type", RETRY)
def test_retryable_errors_are_retried(srv, error_type):
    srv.provider = StubProvider(error=error_for(error_type))
    with pytest.raises(anthropic.APIStatusError) as err:
        anthropic_client(srv, max_retries=1).messages.create(
            model="claude/haiku-5-5", max_tokens=10, messages=[{"role": "user", "content": "x"}]
        )
    assert err.value.type == error_type
    assert srv.seen == 2

    srv.seen = 0
    with pytest.raises(openai.APIStatusError) as err:
        openai_client(srv, max_retries=1).chat.completions.create(
            model="claude/haiku-5-5", max_tokens=10, messages=[{"role": "user", "content": "x"}]
        )
    assert err.value.type == error_type
    assert srv.seen == 2


def test_unsupported_and_unauthorized_parse_and_do_not_retry(srv):
    with pytest.raises(anthropic.BadRequestError) as err:
        anthropic_client(srv).messages.create(
            model="sonnet-5-5", max_tokens=10, messages=[{"role": "user", "content": "x"}]
        )
    assert err.value.type == "unsupported"
    with pytest.raises(openai.BadRequestError) as err:
        openai_client(srv).chat.completions.create(model="sonnet-5-5", messages=[{"role": "user", "content": "x"}])
    assert (err.value.type, err.value.param) == ("unsupported", "model")
    with pytest.raises(anthropic.AuthenticationError) as err:
        anthropic.Anthropic(api_key="wrong", base_url=f"http://127.0.0.1:{srv.port}").messages.create(
            model="claude/haiku-5-5", max_tokens=10, messages=[{"role": "user", "content": "x"}]
        )
    assert err.value.type == "unauthorized"
    with pytest.raises(openai.AuthenticationError) as err:
        openai.OpenAI(api_key="wrong", base_url=f"http://127.0.0.1:{srv.port}/v1").chat.completions.create(
            model="claude/haiku-5-5", messages=[{"role": "user", "content": "x"}]
        )
    assert err.value.type == "unauthorized"
    assert srv.seen == 4


def test_models_list_through_openai_sdk(srv):
    ids = [model.id for model in openai_client(srv).models.list()]
    assert "claude/sonnet-5-5" in ids
