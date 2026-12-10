"""HTTP app: auth, body limit, routing to the api layer and a provider, response headers, logging."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import datetime, timezone

from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request as HttpRequest
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from tollfree import api
from tollfree.config import Config
from tollfree.errors import TollfreeError
from tollfree.guard import Guard
from tollfree.health import health_report
from tollfree.models import ModelEntry
from tollfree.providers import Provider
from tollfree.queue import Queues

log = logging.getLogger("tollfree")

# 20 base64 images of a couple of MB each, plus text.
MAX_BODY_BYTES = 40 * 1024 * 1024


class _ClientGone(Exception):
    pass


def create_app(
    config: Config, api_key: str, providers: dict[str, Provider] | None = None, guard: Guard | None = None
) -> Starlette:
    providers = providers or {}
    key = api_key.encode()
    queues = Queues(config.providers)
    # Per registered provider, for GET /health. In memory; a restart clears it.
    outcomes: dict[str, dict] = {name: {"last_success_at": None, "last_error": None} for name in providers}

    async def serve(provider: Provider, parsed: api.Request) -> api.Result:
        """Wait for the provider's slot; the provider gets what is left of the deadline.
        Providers check the usage guard inside run(), so that happens after the slot is taken."""
        async with queues[parsed.model.provider].slot(parsed.model.timeout_s) as remaining_s:
            return await provider.run(replace(parsed, model=replace(parsed.model, timeout_s=remaining_s)))

    def authorized(request: HttpRequest) -> bool:
        # Anthropic SDKs send x-api-key; OpenAI SDKs send Authorization: Bearer.
        candidates = [request.headers.get("x-api-key")]
        auth = request.headers.get("authorization", "")
        if auth[:7].lower() == "bearer ":
            candidates.append(auth[7:].strip())
        return any(c and hmac.compare_digest(c.encode(), key) for c in candidates)

    async def unavailable_reason(model: ModelEntry) -> str | None:
        provider = providers.get(model.provider)
        if provider is None:
            return f"provider {model.provider} is not available in this build"
        # In a thread: codex runs `codex login status`, which can take seconds.
        return await asyncio.to_thread(provider.unavailable_reason)

    def error_response(
        api_name: str, error: TollfreeError, request_id: str, model: ModelEntry | None, ignored: list[str]
    ) -> JSONResponse:
        headers = _headers(request_id, model, model.native if model else None, ignored)
        if not error.should_retry:
            headers["x-should-retry"] = "false"
        if error.retry_after_s is not None:
            headers["retry-after"] = str(error.retry_after_s)
        return JSONResponse(api.render_error(api_name, error), status_code=error.status, headers=headers)

    def endpoint(api_name: str, handler: Callable[[HttpRequest, str], Awaitable[Response]]):
        async def route(request: HttpRequest) -> Response:
            request_id = f"req_{uuid.uuid4().hex}"
            if not authorized(request):
                error = TollfreeError("unauthorized", "missing or wrong tollfree API key")
                _log(request_id, None, error.status, error.type, 0.0)
                return error_response(api_name, error, request_id, None, [])
            return await handler(request, request_id)

        return route

    async def completion(request: HttpRequest, request_id: str, api_name: str) -> Response:
        started = time.monotonic()
        parsed: api.Request | None = None
        try:
            body = await _read_json(request)
            if api_name == "openai":
                parsed = api.parse_openai(body, config.models, request_id)
            else:
                parsed = api.parse_anthropic(body, dict(request.headers), config.models, request_id)
            if parsed.ignored:
                log.info("request %s ignored fields: %s", request_id, ", ".join(parsed.ignored))
            provider = providers.get(parsed.model.provider)
            if provider is None:
                raise TollfreeError(
                    "provider_missing", f"provider {parsed.model.provider} is not available in this build",
                    extra={"provider": parsed.model.provider},
                )
            result = api.check_result(parsed, await _run_until_disconnect(request, serve(provider, parsed)))
        except _ClientGone:
            _log(request_id, parsed, 499, "client_disconnected", started)
            return Response(status_code=499)
        except TollfreeError as error:
            _log(request_id, parsed, error.status, error.type, started)
            if parsed is not None and parsed.model.provider in outcomes:
                outcomes[parsed.model.provider]["last_error"] = {"type": error.type, "at": _now_iso()}
            return error_response(api_name, error, request_id, parsed.model if parsed else None, parsed.ignored if parsed else [])

        render = api.render_openai if api_name == "openai" else api.render_anthropic
        headers = _headers(request_id, parsed.model, result.native_model, parsed.ignored)
        if result.input_tokens is None or result.output_tokens is None:
            headers["tollfree-usage"] = "unavailable"
        if result.upstream_requests is not None:
            headers["tollfree-upstream-requests"] = str(result.upstream_requests)
        _log(request_id, parsed, 200, None, started, result)
        outcomes[parsed.model.provider]["last_success_at"] = _now_iso()
        return JSONResponse(render(parsed, result), headers=headers)

    async def chat_completions(request: HttpRequest, request_id: str) -> Response:
        return await completion(request, request_id, "openai")

    async def messages(request: HttpRequest, request_id: str) -> Response:
        return await completion(request, request_id, "anthropic")

    async def list_models(request: HttpRequest, request_id: str) -> Response:
        data = []
        for model in config.models.values():
            reason = await unavailable_reason(model)
            data.append({
                "id": model.id,
                "object": "model",
                "created": 0,
                "owned_by": model.provider,
                "available": reason is None,
                "unavailable_reason": reason,
            })
        return JSONResponse({"object": "list", "data": data}, headers={"tollfree-request-id": request_id})

    async def health(request: HttpRequest, request_id: str) -> Response:
        # In a thread: it runs each CLI's --version and status command.
        report = await asyncio.to_thread(health_report, guard, queues.snapshot(), providers, outcomes)
        return JSONResponse(report, headers={"tollfree-request-id": request_id})

    app = Starlette(routes=[
        Route("/v1/chat/completions", endpoint("openai", chat_completions), methods=["POST"]),
        Route("/v1/messages", endpoint("anthropic", messages), methods=["POST"]),
        Route("/v1/models", endpoint("openai", list_models), methods=["GET"]),
        Route("/health", endpoint("openai", health), methods=["GET"]),
    ])
    app.state.config = config
    app.state.queues = queues
    return app


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _headers(request_id: str, model: ModelEntry | None, native: str | None, ignored: list[str]) -> dict[str, str]:
    headers = {"tollfree-request-id": request_id}
    if model is not None:
        headers["tollfree-provider"] = model.provider
        headers["tollfree-native-model"] = native or model.native
    if ignored:
        headers["tollfree-ignored"] = ", ".join(ignored)
    return headers


async def _read_json(request: HttpRequest):
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        raise TollfreeError("unsupported", f"body: larger than {MAX_BODY_BYTES} bytes", field="body")
    chunks, size = [], 0
    try:
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_BODY_BYTES:
                raise TollfreeError("unsupported", f"body: larger than {MAX_BODY_BYTES} bytes", field="body")
            chunks.append(chunk)
    except ClientDisconnect as exc:
        raise _ClientGone() from exc
    try:
        return json.loads(b"".join(chunks))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise TollfreeError("unsupported", "body: not valid JSON", field="body") from exc


async def _run_until_disconnect(request: HttpRequest, work: Awaitable[api.Result]) -> api.Result:
    """Run the provider call; if the caller disconnects first, cancel it (which kills the CLI)."""
    task = asyncio.ensure_future(work)

    async def watch() -> None:
        # The body is fully read, so the next message the server sends is http.disconnect.
        while (await request.receive())["type"] != "http.disconnect":
            pass

    watcher = asyncio.create_task(watch())
    try:
        await asyncio.wait({task, watcher}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for pending in (task, watcher):
            if not pending.done():
                pending.cancel()
        await asyncio.gather(task, watcher, return_exceptions=True)
    if task.cancelled():
        raise _ClientGone()
    return task.result()


def _log(request_id, parsed, status, error_type, started, result=None) -> None:
    elapsed_ms = int((time.monotonic() - started) * 1000) if started else 0
    log.info(
        "request %s model=%s provider=%s status=%s error=%s ms=%d input_tokens=%s output_tokens=%s",
        request_id,
        parsed.model.id if parsed else None,
        parsed.model.provider if parsed else None,
        status,
        error_type,
        elapsed_ms,
        result.input_tokens if result else None,
        result.output_tokens if result else None,
    )
