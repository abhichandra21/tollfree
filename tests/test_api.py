"""Request surface, responses, JSON-schema replies and errors."""

import asyncio
import json

import httpx
import pytest

from tollfree.api import ImagePart, Result, TextPart
from tollfree.app import MAX_BODY_BYTES, create_app
from tollfree.errors import ERRORS, TollfreeError
from tests.helpers import API_KEY, IMAGE_B64, StubProvider, make_config

pytestmark = pytest.mark.anyio

OPENAI = "/v1/chat/completions"
ANTHROPIC = "/v1/messages"
AUTH = {"x-api-key": API_KEY}


def stubs(**by_provider):
    return {name: by_provider.get(name, StubProvider()) for name in ("claude", "codex", "agy")}


async def call(path, body, providers=None, headers=None, raw=None):
    app = create_app(make_config(), API_KEY, providers if providers is not None else stubs())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://tollfree") as client:
        if raw is not None:
            return await client.post(path, content=raw, headers={**AUTH, **(headers or {})})
        return await client.post(path, json=body, headers={**AUTH, **(headers or {})})


def oa(**fields):
    body = {"model": "claude/sonnet-5-5", "messages": [{"role": "user", "content": "hi"}]}
    body.update(fields)
    return body


def an(**fields):
    body = {"model": "claude/sonnet-5-5", "max_tokens": 100, "messages": [{"role": "user", "content": "hi"}]}
    body.update(fields)
    return body


def assert_unsupported(response, field):
    assert response.status_code == 400, response.text
    assert response.headers["x-should-retry"] == "false"
    body = response.json()
    if "type" in body and body["type"] == "error":  # Anthropic shape
        assert body["error"]["type"] == "unsupported"
        assert field in body["error"]["message"]
    else:
        assert body["error"]["type"] == "unsupported"
        assert body["error"]["param"] == field


async def run_one(path, body, provider=None, headers=None):
    """Return (response, the Request the stub provider received)."""
    stub = provider or StubProvider()
    response = await call(path, body, stubs(claude=stub, codex=stub, agy=stub), headers)
    return response, (stub.requests[0] if stub.requests else None)


# ---------------------------------------------------------------- endpoints and auth


@pytest.mark.parametrize("method, path", [("POST", OPENAI), ("POST", ANTHROPIC), ("GET", "/v1/models"), ("GET", "/health")])
@pytest.mark.parametrize("headers", [{}, {"x-api-key": "wrong"}, {"authorization": "Bearer wrong"}, {"authorization": API_KEY}])
async def test_every_endpoint_requires_the_key(method, path, headers):
    app = create_app(make_config(), API_KEY, stubs())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://tollfree") as client:
        response = await client.request(method, path, json=oa() if path == OPENAI else an(), headers=headers)
    assert response.status_code == 401
    assert response.headers["x-should-retry"] == "false"
    body = response.json()
    error_type = body["error"]["type"]
    assert error_type == "unauthorized"
    assert ("type" in body) == (path == ANTHROPIC)  # Anthropic error shape only on /v1/messages


@pytest.mark.parametrize("headers", [{"x-api-key": API_KEY}, {"authorization": f"Bearer {API_KEY}"}])
async def test_both_auth_header_forms_work(headers):
    app = create_app(make_config(), API_KEY, stubs())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://tollfree") as client:
        response = await client.post(OPENAI, json=oa(), headers=headers)
    assert response.status_code == 200


async def test_models_lists_registry_with_availability():
    app = create_app(make_config(), API_KEY, {"claude": StubProvider()})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://tollfree") as client:
        response = await client.get("/v1/models", headers=AUTH)
    data = {m["id"]: m for m in response.json()["data"]}
    assert set(data) == {"claude/sonnet-5-5", "claude/haiku-5-5", "codex/test-model", "agy/text-only"}
    assert data["claude/sonnet-5-5"]["available"] is True
    assert data["codex/test-model"]["available"] is False
    assert "codex" in data["codex/test-model"]["unavailable_reason"]


async def test_unbuilt_provider_is_provider_missing():
    response = await call(OPENAI, oa(model="codex/test-model"), providers={})
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "provider_missing"


# ---------------------------------------------------------------- model, system, user input, text


@pytest.mark.parametrize("model", ["sonnet-5-5", "claude-sonnet-5-5", "claude/unknown", "openai/gpt", None])
@pytest.mark.parametrize("path", [OPENAI, ANTHROPIC])
async def test_unknown_or_bare_model_is_rejected(path, model):
    body = (oa if path == OPENAI else an)(model=model)
    if model is None:
        del body["model"]
    assert_unsupported(await call(path, body), "model")


@pytest.mark.parametrize("role", ["system", "developer"])
async def test_openai_system_or_developer_first(role):
    response, req = await run_one(OPENAI, oa(messages=[
        {"role": role, "content": [{"type": "text", "text": "be terse"}]},
        {"role": "user", "content": "hi"},
    ]))
    assert response.status_code == 200
    assert req.system == "be terse"
    assert req.content == [TextPart("hi")]


@pytest.mark.parametrize("system", ["be terse", [{"type": "text", "text": "be terse"}]])
async def test_anthropic_system(system):
    response, req = await run_one(ANTHROPIC, an(system=system))
    assert response.status_code == 200
    assert req.system == "be terse"


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}],
    [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
    [{"role": "user", "content": "a"}, {"role": "system", "content": "late system"}],
    [{"role": "system", "content": "only system"}],
    [{"role": "tool", "content": "x"}],
    [],
])
async def test_openai_history_rejected(messages):
    assert_unsupported(await call(OPENAI, oa(messages=messages)), "messages")


async def test_anthropic_history_rejected():
    messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    assert_unsupported(await call(ANTHROPIC, an(messages=messages)), "messages")


async def test_anthropic_prefilled_assistant_rejected():
    messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "{"}]
    response = await call(ANTHROPIC, an(messages=messages))
    assert_unsupported(response, "messages[1]")
    assert "prefilled" in response.json()["error"]["message"]


async def test_text_parts_kept_in_order():
    response, req = await run_one(OPENAI, oa(messages=[{"role": "user", "content": [
        {"type": "text", "text": "one"}, {"type": "text", "text": "two"},
    ]}]))
    assert response.status_code == 200
    assert req.content == [TextPart("one"), TextPart("two")]


@pytest.mark.parametrize("path, message", [
    (OPENAI, {"role": "user", "content": "hi", "name": "bob"}),
    (ANTHROPIC, {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}),
])
async def test_unlisted_nested_fields_rejected(path, message):
    response = await call(path, (oa if path == OPENAI else an)(messages=[message]))
    assert response.status_code == 400
    assert response.headers["x-should-retry"] == "false"


# ---------------------------------------------------------------- images


def oa_image(url):
    return oa(messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "describe"},
    ]}])


def an_image(source, count=1):
    blocks = [{"type": "image", "source": source} for _ in range(count)]
    return an(messages=[{"role": "user", "content": [*blocks, {"type": "text", "text": "describe"}]}])


JPEG = {"type": "base64", "media_type": "image/jpeg", "data": IMAGE_B64}


@pytest.mark.parametrize("kind", ["jpeg", "png", "webp", "gif"])
async def test_openai_data_url_images(kind):
    response, req = await run_one(OPENAI, oa_image(f"data:image/{kind};base64,{IMAGE_B64}"))
    assert response.status_code == 200
    assert isinstance(req.content[0], ImagePart)
    assert req.content[0].media_type == f"image/{kind}"
    assert req.content[1] == TextPart("describe")


@pytest.mark.parametrize("url", [
    "https://example.com/a.jpg",
    f"data:image/bmp;base64,{IMAGE_B64}",
    "data:image/jpeg;base64,not base64!!",
    f"data:image/jpeg,{IMAGE_B64}",
])
async def test_openai_bad_image_urls_rejected(url):
    assert_unsupported(await call(OPENAI, oa_image(url)), "messages[0].content[0].image_url.url")


async def test_openai_image_detail_rejected():
    body = oa(messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{IMAGE_B64}", "detail": "high"}},
    ]}])
    assert_unsupported(await call(OPENAI, body), "messages[0].content[0].image_url.detail")


async def test_anthropic_base64_image():
    response, req = await run_one(ANTHROPIC, an_image(JPEG))
    assert response.status_code == 200
    assert req.content[0] == ImagePart("image/jpeg", __import__("base64").b64decode(IMAGE_B64))


@pytest.mark.parametrize("source, field", [
    ({"type": "url", "url": "https://example.com/a.jpg"}, "source.type"),
    (dict(JPEG, media_type="image/bmp"), "source.media_type"),
    (dict(JPEG, data="%%%"), "source.data"),
])
async def test_anthropic_bad_images_rejected(source, field):
    response = await call(ANTHROPIC, an_image(source))
    assert response.status_code == 400
    assert field in response.json()["error"]["message"]


@pytest.mark.parametrize("path", [OPENAI, ANTHROPIC])
async def test_twenty_images_accepted_twenty_one_rejected(path):
    def body(count):
        if path == ANTHROPIC:
            return an_image(JPEG, count)
        parts = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{IMAGE_B64}"}}] * count
        return oa(messages=[{"role": "user", "content": parts}])

    assert (await call(path, body(20))).status_code == 200
    response = await call(path, body(21))
    assert response.status_code == 400
    assert "at most 20" in response.text


async def test_images_on_text_only_model_rejected():
    body = an_image(JPEG)
    body["model"] = "agy/text-only"
    del body["max_tokens"]
    response = await call(ANTHROPIC, body)
    assert response.status_code == 400
    assert "does not accept images" in response.text


async def test_body_over_limit_rejected():
    response = await call(OPENAI, None, raw=b"x" * (MAX_BODY_BYTES + 1), headers={"content-type": "application/json"})
    assert_unsupported(response, "body")


async def test_body_not_json_rejected():
    assert_unsupported(await call(OPENAI, None, raw=b"{nope"), "body")


# ---------------------------------------------------------------- output limit


@pytest.mark.parametrize("path, name", [(OPENAI, "max_tokens"), (OPENAI, "max_completion_tokens"), (ANTHROPIC, "max_tokens")])
async def test_enforced_max_tokens_passed(path, name):
    body = (oa if path == OPENAI else an)(**{name: 300})
    response, req = await run_one(path, body)
    assert response.status_code == 200
    assert req.max_tokens == 300
    assert "tollfree-ignored" not in response.headers or name not in response.headers["tollfree-ignored"]


@pytest.mark.parametrize("path, name", [(OPENAI, "max_tokens"), (OPENAI, "max_completion_tokens"), (ANTHROPIC, "max_tokens")])
async def test_hint_max_tokens_dropped_and_echoed(path, name):
    body = (oa if path == OPENAI else an)(model="codex/test-model", **{name: 5})
    response, req = await run_one(path, body)
    assert response.status_code == 200
    assert req.max_tokens is None
    assert name in response.headers["tollfree-ignored"].split(", ")


@pytest.mark.parametrize("path", [OPENAI, ANTHROPIC])
async def test_unsupported_max_tokens_rejected(path):
    body = (oa if path == OPENAI else an)(model="agy/text-only", max_tokens=5)
    assert_unsupported(await call(path, body), "max_tokens")


@pytest.mark.parametrize("value", [0, -1, "100", 1.5, True])
async def test_bad_max_tokens_rejected(value):
    assert_unsupported(await call(OPENAI, oa(max_tokens=value)), "max_tokens")


async def test_both_openai_limits_rejected():
    assert_unsupported(await call(OPENAI, oa(max_tokens=5, max_completion_tokens=5)), "max_completion_tokens")


# ---------------------------------------------------------------- thinking and effort


@pytest.mark.parametrize("value", ["low", "high", "max"])
async def test_openai_reasoning_effort(value):
    response, req = await run_one(OPENAI, oa(reasoning_effort=value))
    assert response.status_code == 200
    assert (req.effort, req.thinking) == (value, None)


async def test_openai_reasoning_effort_none_on_always_thinking_model_is_flagged():
    response, req = await run_one(OPENAI, oa(reasoning_effort="none"))
    assert response.status_code == 200
    assert (req.thinking, req.effort) == (None, None)
    assert "thinking" in response.headers["tollfree-ignored"].split(", ")


async def test_openai_reasoning_effort_none_turns_thinking_off_where_possible():
    response, req = await run_one(OPENAI, oa(model="codex/test-model", reasoning_effort="none"))
    assert response.status_code == 200
    assert (req.thinking, req.effort) == ("off", None)
    assert "thinking" not in response.headers.get("tollfree-ignored", "")


async def test_openai_reasoning_effort_not_in_model_list_rejected():
    assert_unsupported(await call(OPENAI, oa(reasoning_effort="ultra")), "reasoning_effort")
    assert_unsupported(await call(OPENAI, oa(model="codex/test-model", reasoning_effort="max")), "reasoning_effort")


@pytest.mark.parametrize("thinking, expected, flagged", [
    ({"type": "disabled"}, None, True),
    ({"type": "between_tools"}, None, True),
    ({"type": "adaptive"}, "on", False),
    (None, None, False),
])
async def test_anthropic_thinking_types_on_always_thinking_model(thinking, expected, flagged):
    body = an() if thinking is None else an(thinking=thinking)
    response, req = await run_one(ANTHROPIC, body)
    assert response.status_code == 200
    assert req.thinking == expected
    assert req.effort is None
    assert ("thinking" in response.headers.get("tollfree-ignored", "").split(", ")) == flagged


@pytest.mark.parametrize("kind", ["disabled", "between_tools"])
async def test_anthropic_thinking_off_where_the_model_can(kind):
    response, req = await run_one(ANTHROPIC, an(model="codex/test-model", thinking={"type": kind}))
    assert response.status_code == 200
    assert req.thinking == "off"


async def test_anthropic_thinking_budget_tokens_rejected():
    response = await call(ANTHROPIC, an(thinking={"type": "enabled", "budget_tokens": 1024}))
    assert_unsupported(response, "thinking.budget_tokens")


async def test_anthropic_unknown_thinking_type_rejected():
    assert_unsupported(await call(ANTHROPIC, an(thinking={"type": "maximal"})), "thinking.type")


async def test_anthropic_thinking_on_for_model_without_levels_rejected():
    body = an(model="agy/text-only", thinking={"type": "adaptive"})
    del body["max_tokens"]
    assert_unsupported(await call(ANTHROPIC, body), "thinking.type")


async def test_anthropic_effort_separate_from_thinking():
    response, req = await run_one(ANTHROPIC, an(thinking={"type": "adaptive"}, output_config={"effort": "medium"}))
    assert response.status_code == 200
    assert (req.thinking, req.effort) == ("on", "medium")


async def test_anthropic_effort_not_in_model_list_rejected():
    assert_unsupported(await call(ANTHROPIC, an(output_config={"effort": "ultra"})), "output_config.effort")
    assert_unsupported(await call(ANTHROPIC, an(output_config={"effort": "off"})), "output_config.effort")


SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}, "score": {"type": "integer"}},
    "required": ["ok", "score"],
    "additionalProperties": False,
}


async def test_threshold_sonnet_shape_between_tools_effort_high_json_schema_accepted():
    body = an(
        thinking={"type": "between_tools"},
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    stub = StubProvider(Result('{"ok": true, "score": 3}', "claude-sonnet-5-5", "end_turn", 10, 5))
    response, req = await run_one(ANTHROPIC, body, stub)
    assert response.status_code == 200, response.text
    assert (req.thinking, req.effort, req.json_schema) == (None, "high", SCHEMA)
    assert "thinking" in response.headers["tollfree-ignored"].split(", ")


# ---------------------------------------------------------------- JSON output


async def test_openai_json_schema_accepted():
    body = oa(response_format={"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": SCHEMA}})
    response, req = await run_one(OPENAI, body, StubProvider(Result('{"ok": true, "score": 1}', "claude-sonnet-5-5", "end_turn")))
    assert response.status_code == 200
    assert req.json_schema == SCHEMA


@pytest.mark.parametrize("fmt", [{"type": "json_object"}, {"type": "text"}])
async def test_openai_json_object_rejected(fmt):
    assert_unsupported(await call(OPENAI, oa(response_format=fmt)), "response_format.type")


@pytest.mark.parametrize("path", [OPENAI, ANTHROPIC])
async def test_invalid_schema_rejected(path):
    bad = {"type": "not-a-type"}
    if path == OPENAI:
        body = oa(response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": bad}})
        field = "response_format.json_schema.schema"
    else:
        body = an(output_config={"format": {"type": "json_schema", "schema": bad}})
        field = "output_config.format.schema"
    assert_unsupported(await call(path, body), field)


async def test_schema_on_model_without_json_schema_rejected():
    body = oa(model="agy/text-only", response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}})
    assert_unsupported(await call(OPENAI, body), "response_format.json_schema.schema")


# ---------------------------------------------------------------- ignored and rejected fields


async def test_openai_ignored_fields_echoed():
    response, _ = await run_one(OPENAI, oa(temperature=0.2, top_p=0.9, user="me", metadata={"a": "b"}, stream=False, n=1))
    assert response.status_code == 200
    assert response.headers["tollfree-ignored"].split(", ") == ["temperature", "top_p", "user", "metadata", "stream", "n"]


async def test_anthropic_ignored_fields_and_headers_echoed():
    headers = {"anthropic-version": "2023-06-01", "anthropic-beta": "something", "x-stainless-lang": "python"}
    response, _ = await run_one(ANTHROPIC, an(temperature=0.2, metadata={"user_id": "u"}), headers=headers)
    assert response.status_code == 200
    assert response.headers["tollfree-ignored"].split(", ") == ["temperature", "metadata", "anthropic-version", "anthropic-beta"]


async def test_sdk_headers_do_not_cause_400():
    headers = {"x-stainless-os": "Linux", "user-agent": "OpenAI/Python", "openai-organization": "x"}
    response, _ = await run_one(OPENAI, oa(), headers=headers)
    assert response.status_code == 200
    assert "tollfree-ignored" not in response.headers


@pytest.mark.parametrize("field, value", [
    ("stream", True), ("tools", [{"type": "function"}]), ("tool_choice", "auto"), ("functions", [{}]),
    ("n", 2), ("logprobs", True), ("stop", ["\n"]), ("frequency_penalty", 0.5),
])
async def test_openai_rejected_fields(field, value):
    assert_unsupported(await call(OPENAI, oa(**{field: value})), field)


@pytest.mark.parametrize("field, value", [
    ("stream", True), ("tools", [{"name": "t"}]), ("tool_choice", {"type": "auto"}), ("stop_sequences", ["\n"]),
    ("fallbacks", "default"), ("top_k", 5),
])
async def test_anthropic_rejected_fields(field, value):
    assert_unsupported(await call(ANTHROPIC, an(**{field: value})), field)


async def test_rejected_before_any_cli_runs():
    stub = StubProvider()
    await call(OPENAI, oa(tools=[{}]), stubs(claude=stub))
    assert stub.requests == []


# ---------------------------------------------------------------- responses


@pytest.mark.parametrize("stop, finish", [("end_turn", "stop"), ("max_tokens", "length"), ("refusal", "content_filter")])
async def test_stop_reasons_translated(stop, finish):
    result = Result("answer", "claude-sonnet-5-5", stop, 10, 3)
    oa_resp, _ = await run_one(OPENAI, oa(), StubProvider(result))
    an_resp, _ = await run_one(ANTHROPIC, an(), StubProvider(result))
    assert oa_resp.json()["choices"][0]["finish_reason"] == finish
    assert an_resp.json()["stop_reason"] == stop


async def test_refusal_shapes():
    result = Result("I can't help with that.", "claude-sonnet-5-5", "refusal", 10, 3)
    oa_resp, _ = await run_one(OPENAI, oa(), StubProvider(result))
    an_resp, _ = await run_one(ANTHROPIC, an(), StubProvider(result))
    assert oa_resp.status_code == an_resp.status_code == 200
    message = oa_resp.json()["choices"][0]["message"]
    assert message["content"] is None and message["refusal"] == "I can't help with that."
    assert an_resp.json()["content"] == [{"type": "text", "text": "I can't help with that."}]


async def test_success_shapes_and_headers():
    result = Result("answer", "claude-sonnet-5-5", "end_turn", 10, 3)
    oa_resp, _ = await run_one(OPENAI, oa(), StubProvider(result))
    an_resp, _ = await run_one(ANTHROPIC, an(), StubProvider(result))
    for response in (oa_resp, an_resp):
        assert response.headers["tollfree-request-id"].startswith("req_")
        assert response.headers["tollfree-provider"] == "claude"
        assert response.headers["tollfree-native-model"] == "claude-sonnet-5-5"
        assert "tollfree-usage" not in response.headers
    body = oa_resp.json()
    assert body["model"] == "claude-sonnet-5-5"
    assert body["choices"][0]["message"]["content"] == "answer"
    assert body["usage"] == {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
    body = an_resp.json()
    assert body["model"] == "claude-sonnet-5-5"
    assert body["content"] == [{"type": "text", "text": "answer"}]
    assert body["usage"] == {"input_tokens": 10, "output_tokens": 3}


async def test_usage_unavailable():
    response, _ = await run_one(ANTHROPIC, an(), StubProvider(Result("answer", "claude-sonnet-5-5", "end_turn")))
    assert response.headers["tollfree-usage"] == "unavailable"
    assert response.json()["usage"] == {"input_tokens": 0, "output_tokens": 0}


@pytest.mark.parametrize("path", [OPENAI, ANTHROPIC])
async def test_model_mismatch(path):
    stub = StubProvider(Result("answer", "claude-haiku-5-5", "end_turn"))
    response, _ = await run_one(path, (oa if path == OPENAI else an)(), stub)
    assert response.status_code == 502
    assert response.headers["x-should-retry"] == "false"
    assert "answer" not in response.text
    error = response.json()["error"]
    assert error["type"] == "model_mismatch"
    assert (error["requested"], error["served"]) == ("claude-sonnet-5-5", "claude-haiku-5-5")


async def test_hint_model_never_reports_length():
    stub = StubProvider(Result("answer", "test-model", "max_tokens"))
    response, _ = await run_one(OPENAI, oa(model="codex/test-model", max_tokens=5), stub)
    assert response.status_code == 502
    assert response.json()["error"]["type"] == "provider_error"


# ---------------------------------------------------------------- JSON-schema replies


def schema_body():
    return an(output_config={"format": {"type": "json_schema", "schema": SCHEMA}})


async def schema_reply(text, stop="end_turn"):
    response, _ = await run_one(ANTHROPIC, schema_body(), StubProvider(Result(text, "claude-sonnet-5-5", stop)))
    return response


async def test_schema_reply_valid():
    response = await schema_reply('  {"ok": true, "score": 2}\n')
    assert response.status_code == 200
    assert json.loads(response.json()["content"][0]["text"]) == {"ok": True, "score": 2}


async def test_schema_reply_exact_repeat_kept_once():
    response = await schema_reply('{"ok": true, "score": 2}\n{"ok": true, "score": 2}')
    assert response.status_code == 200
    assert response.json()["content"][0]["text"] == '{"ok": true, "score": 2}'


@pytest.mark.parametrize("text, message", [
    ('{"ok": true, "score": 2}{"ok": false, "score": 2}', "different JSON values"),
    ('{"ok": "false", "score": 2}', "at ok"),
    ('{"ok": true}', "required"),
    ("Here you go: {}", "not valid JSON"),
    ("", "empty"),
])
async def test_schema_reply_mismatch(text, message):
    response = await schema_reply(text)
    assert response.status_code == 502
    assert response.headers["x-should-retry"] == "false"
    error = response.json()["error"]
    assert error["type"] == "schema_mismatch"
    assert message in error["message"]


async def test_truncated_schema_reply_returned_with_its_stop_reason():
    response = await schema_reply('{"ok": tr', stop="max_tokens")
    assert response.status_code == 200
    assert response.json()["stop_reason"] == "max_tokens"


# ---------------------------------------------------------------- error table

# The extra fields each error row carries, as a provider or guard would supply them.
EXTRAS = {
    "plan_limit": {"resets_at": "2026-12-09T20:00:00Z", "window": "five_hour"},
    "usage_reserve": {"resets_at": "2026-12-09T20:00:00Z", "percent": 81},
    "logged_out": {"provider": "claude"},
    "provider_error": {"stderr": "last line"},
    "model_mismatch": {"requested": "a", "served": "b"},
}
RETRY_AFTER = {"plan_limit", "usage_reserve", "busy", "upstream_unavailable"}
ROWS = [t for t in ERRORS if t not in ("unauthorized", "unsupported")]  # those two come from real triggers above


@pytest.mark.parametrize("path", [OPENAI, ANTHROPIC])
@pytest.mark.parametrize("error_type", ROWS)
async def test_section_9_rows(path, error_type):
    error = TollfreeError(
        error_type, f"{error_type} happened",
        retry_after_s=120 if error_type in RETRY_AFTER else None,
        extra=EXTRAS.get(error_type),
    )
    response, _ = await run_one(path, (oa if path == OPENAI else an)(), StubProvider(error=error))
    status, retry = ERRORS[error_type]
    assert response.status_code == status
    assert (response.headers.get("x-should-retry") == "false") == (not retry)
    if error_type in RETRY_AFTER:
        assert response.headers["retry-after"] == "120"
    body = response.json()
    assert body["error"]["type"] == error_type
    assert body["error"]["message"] == f"{error_type} happened"
    for key, value in EXTRAS.get(error_type, {}).items():
        assert body["error"][key] == value
    if path == ANTHROPIC:
        assert body["type"] == "error"
    assert response.headers["tollfree-provider"] == "claude"


def test_section_9_table_matches_design():
    assert ERRORS == {
        "unauthorized": (401, False), "unsupported": (400, False), "plan_limit": (429, False),
        "usage_reserve": (429, False), "billing": (402, False), "logged_out": (401, False),
        "provider_missing": (503, False), "busy": (503, True), "upstream_unavailable": (503, True),
        "provider_error": (502, False), "model_mismatch": (502, False), "schema_mismatch": (502, False),
        "timeout": (504, False),
    }


# ---------------------------------------------------------------- caller disconnect


async def test_caller_disconnect_cancels_provider_call():
    stub = StubProvider(hang=True)
    app = create_app(make_config(), API_KEY, stubs(claude=stub))
    body = json.dumps(oa()).encode()
    messages = [{"type": "http.request", "body": body, "more_body": False}]
    disconnected = asyncio.Event()

    async def receive():
        if messages:
            return messages.pop(0)
        await disconnected.wait()
        return {"type": "http.disconnect"}

    sent = []

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": OPENAI, "raw_path": OPENAI.encode(), "query_string": b"", "root_path": "",
        "headers": [(b"x-api-key", API_KEY.encode()), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8096),
    }
    served = asyncio.create_task(app(scope, receive, send))
    while not stub.requests:
        await asyncio.sleep(0.01)
    disconnected.set()
    await asyncio.wait_for(served, 5)
    assert stub.cancelled.is_set()
