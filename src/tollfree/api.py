"""OpenAI Chat Completions and Anthropic Messages shapes <-> one internal Request / Result.

Parsing rejects any field not on the supported list before any CLI runs.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from jsonschema import exceptions as jsonschema_exceptions
from jsonschema import validators

from tollfree.errors import TollfreeError
from tollfree.models import ModelEntry

MAX_IMAGES = 20
IMAGE_MEDIA_TYPES = ("image/jpeg", "image/png", "image/webp", "image/gif")
_DATA_URL = re.compile(r"^data:(image/(?:jpeg|png|webp|gif));base64,(.*)$", re.DOTALL)

Stop = Literal["end_turn", "max_tokens", "refusal"]


@dataclass(frozen=True)
class TextPart:
    text: str


@dataclass(frozen=True)
class ImagePart:
    media_type: str
    data: bytes


@dataclass
class Request:
    """One validated request, the same for both APIs."""

    id: str
    api: Literal["openai", "anthropic"]
    model: ModelEntry
    system: str | None
    content: list[TextPart | ImagePart]
    # Set only when the model's max_tokens mode is `enforced`; a `hint` value is dropped and listed in `ignored`.
    max_tokens: int | None
    # "off" or "on"; None means the request did not say, or asked for off on a model that cannot
    # turn thinking off (then "thinking" is in `ignored`). The provider decides what None means.
    thinking: Literal["off", "on"] | None
    # A level from model.thinking other than "off", or None when the request did not set one.
    effort: str | None
    json_schema: dict | None
    ignored: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Result:
    """What a provider returns. `native_model` is what the CLI reports actually served the request."""

    text: str
    native_model: str
    stop: Stop
    input_tokens: int | None = None
    output_tokens: int | None = None
    # Model requests the CLI sent upstream, when the provider can count them (claude only).
    upstream_requests: int | None = None


# ---------------------------------------------------------------- shared helpers


def _unsupported(field_name: str, message: str) -> TollfreeError:
    return TollfreeError("unsupported", f"{field_name}: {message}", field=field_name)


def _present(body: dict, key: str) -> bool:
    """A field set to null counts as absent."""
    return body.get(key) is not None


def _check_keys(obj: dict, allowed: set[str], where: str) -> None:
    for key in obj:
        if key not in allowed and obj[key] is not None:
            raise _unsupported(f"{where}{key}", "field is not supported")


def resolve_model(registry: dict[str, ModelEntry], model_id: Any) -> ModelEntry:
    if not isinstance(model_id, str) or not model_id:
        raise _unsupported("model", "required; use a '<provider>/<model>' id from GET /v1/models")
    entry = registry.get(model_id)
    if entry is None:
        raise _unsupported("model", f"unknown model {model_id!r}; ids are '<provider>/<model>', see GET /v1/models")
    return entry


def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise _unsupported(name, "must be a positive integer")
    return value


def _apply_max_tokens(model: ModelEntry, value: int | None, name: str, ignored: list[str]) -> int | None:
    if value is None:
        return None
    if model.max_tokens == "enforced":
        return value
    if model.max_tokens == "hint":
        ignored.append(name)
        return None
    raise _unsupported(name, f"model {model.id} does not accept an output limit")


def _check_level(model: ModelEntry, level: str, name: str) -> str:
    levels = [lvl for lvl in model.thinking if lvl != "off"]
    if level not in levels:
        raise _unsupported(name, f"{level!r} is not supported by {model.id}; allowed: {', '.join(levels)}")
    return level


def _thinking_off(model: ModelEntry, ignored: list[str]) -> Literal["off"] | None:
    """A request for thinking off. Models that always think serve it with adaptive thinking, visibly."""
    if "off" in model.thinking:
        return "off"
    ignored.append("thinking")
    return None


def _check_schema(model: ModelEntry, schema: Any, name: str) -> dict:
    if not model.json_schema:
        raise _unsupported(name, f"model {model.id} does not support JSON-schema output")
    if not isinstance(schema, dict):
        raise _unsupported(name, "schema must be a JSON object")
    try:
        validators.validator_for(schema).check_schema(schema)
    except jsonschema_exceptions.SchemaError as exc:
        raise _unsupported(name, f"invalid JSON schema: {exc.message}") from exc
    return schema


def _decode_base64(data: Any, name: str) -> bytes:
    if not isinstance(data, str):
        raise _unsupported(name, "image data must be a base64 string")
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise _unsupported(name, "image data is not valid base64") from exc


def _finish_content(model: ModelEntry, parts: list[TextPart | ImagePart], where: str) -> list[TextPart | ImagePart]:
    images = sum(isinstance(p, ImagePart) for p in parts)
    if images and not model.images:
        raise _unsupported(where, f"model {model.id} does not accept images")
    if images > MAX_IMAGES:
        raise _unsupported(where, f"{images} images; at most {MAX_IMAGES} are allowed")
    if not parts:
        raise _unsupported(where, "user message is empty")
    return parts


# ---------------------------------------------------------------- OpenAI Chat Completions

_OPENAI_FIELDS = {
    "model", "messages", "max_tokens", "max_completion_tokens", "reasoning_effort", "response_format",
    "temperature", "top_p", "user", "metadata", "stream", "n",
}
_OPENAI_IGNORED = ("temperature", "top_p", "user", "metadata")
_OPENAI_REJECTED = ("tools", "tool_choice", "functions", "logprobs", "stop")


def parse_openai(body: Any, registry: dict[str, ModelEntry], request_id: str) -> Request:
    if not isinstance(body, dict):
        raise _unsupported("body", "must be a JSON object")
    for name in _OPENAI_REJECTED:
        if _present(body, name):
            raise _unsupported(name, "not supported in tollfree v1")
    if body.get("stream") is True:
        raise _unsupported("stream", "streaming is not supported in tollfree v1")
    _check_keys(body, _OPENAI_FIELDS, "")
    model = resolve_model(registry, body.get("model"))

    ignored = [name for name in _OPENAI_IGNORED if _present(body, name)]
    if body.get("stream") is False:
        ignored.append("stream")
    if _present(body, "n"):
        if body["n"] != 1 or type(body["n"]) is not int:
            raise _unsupported("n", "only n=1 is supported")
        ignored.append("n")

    system, content = _openai_messages(body.get("messages"), model)

    max_tokens = None
    if _present(body, "max_tokens") and _present(body, "max_completion_tokens"):
        raise _unsupported("max_completion_tokens", "send max_tokens or max_completion_tokens, not both")
    for name in ("max_tokens", "max_completion_tokens"):
        if _present(body, name):
            max_tokens = _apply_max_tokens(model, _positive_int(body[name], name), name, ignored)

    thinking = effort = None
    if _present(body, "reasoning_effort"):
        value = body["reasoning_effort"]
        if not isinstance(value, str):
            raise _unsupported("reasoning_effort", "must be a string")
        if value == "none":
            thinking = _thinking_off(model, ignored)
        else:
            effort = _check_level(model, value, "reasoning_effort")

    json_schema = None
    if _present(body, "response_format"):
        json_schema = _openai_response_format(body["response_format"], model)

    return Request(
        id=request_id, api="openai", model=model, system=system, content=content, max_tokens=max_tokens,
        thinking=thinking, effort=effort, json_schema=json_schema, ignored=ignored,
    )


def _openai_messages(messages: Any, model: ModelEntry) -> tuple[str | None, list[TextPart | ImagePart]]:
    if not isinstance(messages, list) or not messages:
        raise _unsupported("messages", "required; one optional system or developer message, then exactly one user message")
    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            raise _unsupported(f"messages[{i}]", "must be an object")
        _check_keys(message, {"role", "content"}, f"messages[{i}].")
    roles = [m.get("role") for m in messages]
    system = None
    if roles[0] in ("system", "developer"):
        system = _openai_text(messages[0].get("content"), "messages[0].content")
        roles, messages, offset = roles[1:], messages[1:], 1
    else:
        offset = 0
    if roles != ["user"]:
        raise _unsupported("messages", "v1 takes exactly one user message after an optional system message; history is not supported")
    where = f"messages[{offset}].content"
    raw = messages[0].get("content")
    if isinstance(raw, str):
        return system, _finish_content(model, [TextPart(raw)], where)
    if not isinstance(raw, list):
        raise _unsupported(where, "must be a string or a list of content parts")
    parts: list[TextPart | ImagePart] = []
    for j, part in enumerate(raw):
        pwhere = f"{where}[{j}]"
        if not isinstance(part, dict):
            raise _unsupported(pwhere, "must be an object")
        kind = part.get("type")
        if kind == "text":
            _check_keys(part, {"type", "text"}, f"{pwhere}.")
            if not isinstance(part.get("text"), str):
                raise _unsupported(f"{pwhere}.text", "must be a string")
            parts.append(TextPart(part["text"]))
        elif kind == "image_url":
            _check_keys(part, {"type", "image_url"}, f"{pwhere}.")
            image = part.get("image_url")
            if not isinstance(image, dict):
                raise _unsupported(f"{pwhere}.image_url", "must be an object with a url")
            _check_keys(image, {"url"}, f"{pwhere}.image_url.")
            url = image.get("url")
            match = _DATA_URL.match(url) if isinstance(url, str) else None
            if not match:
                raise _unsupported(
                    f"{pwhere}.image_url.url", "must be a data:image/(jpeg|png|webp|gif);base64,... URL; web URLs are not supported"
                )
            parts.append(ImagePart(match.group(1), _decode_base64(match.group(2), f"{pwhere}.image_url.url")))
        else:
            raise _unsupported(f"{pwhere}.type", f"content part type {kind!r} is not supported")
    return system, _finish_content(model, parts, where)


def _openai_text(content: Any, where: str) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for j, part in enumerate(content):
            if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                raise _unsupported(f"{where}[{j}]", "system content must be text")
            _check_keys(part, {"type", "text"}, f"{where}[{j}].")
            texts.append(part["text"])
        return "\n\n".join(texts)
    raise _unsupported(where, "must be a string or a list of text parts")


def _openai_response_format(value: Any, model: ModelEntry) -> dict:
    if not isinstance(value, dict):
        raise _unsupported("response_format", "must be an object")
    kind = value.get("type")
    if kind != "json_schema":
        raise _unsupported("response_format.type", f"{kind!r} is not supported; use json_schema with a schema")
    _check_keys(value, {"type", "json_schema"}, "response_format.")
    spec = value.get("json_schema")
    if not isinstance(spec, dict) or "schema" not in spec:
        raise _unsupported("response_format.json_schema.schema", "required")
    # name, description and strict describe the schema; tollfree always validates the reply strictly.
    _check_keys(spec, {"schema", "name", "description", "strict"}, "response_format.json_schema.")
    return _check_schema(model, spec["schema"], "response_format.json_schema.schema")


# ---------------------------------------------------------------- Anthropic Messages

_ANTHROPIC_FIELDS = {"model", "messages", "max_tokens", "system", "thinking", "output_config", "temperature", "metadata", "stream"}
_ANTHROPIC_IGNORED = ("temperature", "metadata")
_ANTHROPIC_REJECTED = ("tools", "tool_choice", "stop_sequences", "fallbacks")
ANTHROPIC_IGNORED_HEADERS = ("anthropic-version", "anthropic-beta")
# thinking.type -> internal thinking. "between_tools" thinks only between tool calls, and v1 has no tools.
_THINKING_TYPES = {"disabled": "off", "between_tools": "off", "adaptive": "on"}


def parse_anthropic(body: Any, headers: dict[str, str], registry: dict[str, ModelEntry], request_id: str) -> Request:
    if not isinstance(body, dict):
        raise _unsupported("body", "must be a JSON object")
    for name in _ANTHROPIC_REJECTED:
        if _present(body, name):
            message = "asks for model substitution, which tollfree never does" if name == "fallbacks" else "not supported in tollfree v1"
            raise _unsupported(name, message)
    if body.get("stream") is True:
        raise _unsupported("stream", "streaming is not supported in tollfree v1")
    _check_keys(body, _ANTHROPIC_FIELDS, "")
    model = resolve_model(registry, body.get("model"))

    ignored = [name for name in _ANTHROPIC_IGNORED if _present(body, name)]
    if body.get("stream") is False:
        ignored.append("stream")
    ignored += [name for name in ANTHROPIC_IGNORED_HEADERS if name in headers]

    system = _anthropic_system(body.get("system")) if _present(body, "system") else None
    content = _anthropic_messages(body.get("messages"), model)

    max_tokens = None
    if _present(body, "max_tokens"):
        max_tokens = _apply_max_tokens(model, _positive_int(body["max_tokens"], "max_tokens"), "max_tokens", ignored)

    thinking = _anthropic_thinking(body["thinking"], model, ignored) if _present(body, "thinking") else None

    effort = None
    json_schema = None
    if _present(body, "output_config"):
        config = body["output_config"]
        if not isinstance(config, dict):
            raise _unsupported("output_config", "must be an object")
        _check_keys(config, {"format", "effort"}, "output_config.")
        if _present(config, "effort"):
            if not isinstance(config["effort"], str):
                raise _unsupported("output_config.effort", "must be a string")
            effort = _check_level(model, config["effort"], "output_config.effort")
        if _present(config, "format"):
            fmt = config["format"]
            if not isinstance(fmt, dict) or fmt.get("type") != "json_schema":
                raise _unsupported("output_config.format.type", "only json_schema with a schema is supported")
            _check_keys(fmt, {"type", "schema"}, "output_config.format.")
            if "schema" not in fmt:
                raise _unsupported("output_config.format.schema", "required")
            json_schema = _check_schema(model, fmt["schema"], "output_config.format.schema")

    return Request(
        id=request_id, api="anthropic", model=model, system=system, content=content, max_tokens=max_tokens,
        thinking=thinking, effort=effort, json_schema=json_schema, ignored=ignored,
    )


def _anthropic_thinking(value: Any, model: ModelEntry, ignored: list[str]) -> Literal["off", "on"] | None:
    if not isinstance(value, dict):
        raise _unsupported("thinking", "must be an object")
    kind = value.get("type")
    if kind == "enabled":
        raise _unsupported(
            "thinking.budget_tokens", "token budgets are not supported; use thinking.type adaptive with output_config.effort"
        )
    if kind not in _THINKING_TYPES:
        raise _unsupported("thinking.type", f"{kind!r} is not supported; use disabled, between_tools or adaptive")
    _check_keys(value, {"type"}, "thinking.")
    if _THINKING_TYPES[kind] == "off":
        return _thinking_off(model, ignored)
    if set(model.thinking) <= {"off"}:
        raise _unsupported("thinking.type", f"{model.id} does not support thinking")
    return "on"


def _anthropic_system(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        texts = []
        for j, block in enumerate(value):
            if not isinstance(block, dict) or block.get("type") != "text" or not isinstance(block.get("text"), str):
                raise _unsupported(f"system[{j}]", "system blocks must be text")
            _check_keys(block, {"type", "text"}, f"system[{j}].")
            texts.append(block["text"])
        return "\n\n".join(texts)
    raise _unsupported("system", "must be a string or a list of text blocks")


def _anthropic_messages(messages: Any, model: ModelEntry) -> list[TextPart | ImagePart]:
    if not isinstance(messages, list) or not messages:
        raise _unsupported("messages", "required; exactly one user message")
    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            raise _unsupported(f"messages[{i}]", "must be an object")
        _check_keys(message, {"role", "content"}, f"messages[{i}].")
    roles = [m.get("role") for m in messages]
    if len(roles) > 1 and roles[-1] == "assistant":
        raise _unsupported(f"messages[{len(roles) - 1}]", "prefilled assistant messages are not supported")
    if roles != ["user"]:
        raise _unsupported("messages", "v1 takes exactly one user message; history is not supported")
    raw = messages[0].get("content")
    where = "messages[0].content"
    if isinstance(raw, str):
        return _finish_content(model, [TextPart(raw)], where)
    if not isinstance(raw, list):
        raise _unsupported(where, "must be a string or a list of content blocks")
    parts: list[TextPart | ImagePart] = []
    for j, block in enumerate(raw):
        bwhere = f"{where}[{j}]"
        if not isinstance(block, dict):
            raise _unsupported(bwhere, "must be an object")
        kind = block.get("type")
        if kind == "text":
            _check_keys(block, {"type", "text"}, f"{bwhere}.")
            if not isinstance(block.get("text"), str):
                raise _unsupported(f"{bwhere}.text", "must be a string")
            parts.append(TextPart(block["text"]))
        elif kind == "image":
            _check_keys(block, {"type", "source"}, f"{bwhere}.")
            source = block.get("source")
            if not isinstance(source, dict):
                raise _unsupported(f"{bwhere}.source", "must be an object")
            if source.get("type") != "base64":
                raise _unsupported(f"{bwhere}.source.type", "only base64 image sources are supported; web URLs are not")
            _check_keys(source, {"type", "media_type", "data"}, f"{bwhere}.source.")
            if source.get("media_type") not in IMAGE_MEDIA_TYPES:
                raise _unsupported(f"{bwhere}.source.media_type", f"must be one of {', '.join(IMAGE_MEDIA_TYPES)}")
            parts.append(ImagePart(source["media_type"], _decode_base64(source.get("data"), f"{bwhere}.source.data")))
        else:
            raise _unsupported(f"{bwhere}.type", f"content block type {kind!r} is not supported")
    return _finish_content(model, parts, where)


# ---------------------------------------------------------------- results


def check_result(request: Request, result: Result) -> Result:
    """Checks every provider result passes before it reaches the caller."""
    if result.native_model != request.model.native:
        raise TollfreeError(
            "model_mismatch",
            f"requested {request.model.native} but the CLI reports {result.native_model} served it",
            extra={"requested": request.model.native, "served": result.native_model},
        )
    if result.stop == "max_tokens" and request.model.max_tokens != "enforced":
        raise TollfreeError("provider_error", f"{request.model.id} has no output limit but reported a max_tokens stop")
    # A truncated or refused reply is returned as is, so the caller sees the real stop reason.
    if request.json_schema is not None and result.stop == "end_turn":
        result = replace(result, text=_validate_structured(result.text, request.json_schema))
    return result


def _validate_structured(text: str, schema: dict) -> str:
    """Return the text of the single JSON value in `text` that matches `schema`.

    An exact repeat of the same JSON text (an agy habit) is collapsed to one copy. No coercion.
    """
    decoder = json.JSONDecoder()
    stripped = text.strip()
    copies: list[tuple[str, Any]] = []
    index = 0
    try:
        while index < len(stripped):
            value, end = decoder.raw_decode(stripped, index)
            copies.append((stripped[index:end], value))
            index = end
            while index < len(stripped) and stripped[index].isspace():
                index += 1
    except json.JSONDecodeError as exc:
        raise TollfreeError("schema_mismatch", f"reply is not valid JSON: {exc.msg} at character {exc.pos}") from exc
    if not copies:
        raise TollfreeError("schema_mismatch", "reply is empty, expected one JSON value")
    if any(copy_text != copies[0][0] for copy_text, _ in copies[1:]):
        raise TollfreeError("schema_mismatch", f"reply holds {len(copies)} different JSON values, expected one")
    first_text, value = copies[0]
    error = jsonschema_exceptions.best_match(validators.validator_for(schema)(schema).iter_errors(value))
    if error is not None:
        path = "/".join(str(p) for p in error.absolute_path) or "(root)"
        raise TollfreeError("schema_mismatch", f"reply does not match the schema at {path}: {error.message[:300]}")
    return first_text


_OPENAI_FINISH = {"end_turn": "stop", "max_tokens": "length", "refusal": "content_filter"}


def render_openai(request: Request, result: Result) -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": result.text, "refusal": None}
    if result.stop == "refusal":
        message = {"role": "assistant", "content": None, "refusal": result.text}
    usage_in, usage_out = result.input_tokens or 0, result.output_tokens or 0
    return {
        "id": f"chatcmpl-{request.id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": result.native_model,
        "choices": [{"index": 0, "message": message, "finish_reason": _OPENAI_FINISH[result.stop], "logprobs": None}],
        "usage": {"prompt_tokens": usage_in, "completion_tokens": usage_out, "total_tokens": usage_in + usage_out},
    }


def render_anthropic(request: Request, result: Result) -> dict:
    return {
        "id": f"msg_{request.id}",
        "type": "message",
        "role": "assistant",
        "model": result.native_model,
        "content": [{"type": "text", "text": result.text}] if result.text else [],
        "stop_reason": result.stop,
        "stop_sequence": None,
        "usage": {"input_tokens": result.input_tokens or 0, "output_tokens": result.output_tokens or 0},
    }


def render_error(api: Literal["openai", "anthropic"], error: TollfreeError) -> dict:
    if api == "anthropic":
        return {"type": "error", "error": {"type": error.type, "message": error.message, **error.extra}}
    return {"error": {"message": error.message, "type": error.type, "param": error.field, "code": None, **error.extra}}
