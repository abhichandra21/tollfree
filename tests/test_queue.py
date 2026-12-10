"""Per-provider queue and concurrency limit. Fully offline, no CLI."""

from __future__ import annotations

import asyncio

import pytest

from tollfree.config import ProviderSettings
from tollfree.errors import TollfreeError
from tollfree.queue import ProviderQueue, Queues

pytestmark = pytest.mark.anyio


async def until(condition) -> None:
    """Yield to the event loop until `condition()` holds. No timing involved."""
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition never became true")


class Held:
    """A request that holds a slot until told to finish (stands in for a running CLI)."""

    def __init__(self, queue: ProviderQueue, name: str, log: list[str], run_timeout_s: float = 300.0):
        self.entered = asyncio.Event()
        self.finish = asyncio.Event()
        self.remaining_s: float | None = None
        self.task = asyncio.create_task(self._run(queue, name, log, run_timeout_s))

    async def _run(self, queue, name, log, run_timeout_s):
        async with queue.slot(run_timeout_s) as remaining_s:
            self.remaining_s = remaining_s
            log.append(name)
            self.entered.set()
            await self.finish.wait()


async def test_fifo_order_with_one_slot():
    q = ProviderQueue("claude", 1, 60.0)
    log: list[str] = []
    first = Held(q, "first", log)
    await first.entered.wait()
    waiters = []
    for i, name in enumerate(["a", "b", "c"], start=1):
        waiters.append(Held(q, name, log))
        await until(lambda: q.snapshot()["waiting"] == i)
    assert q.snapshot() == {"running": 1, "waiting": 3}

    first.finish.set()
    for w in waiters:
        await w.entered.wait()
        assert q.snapshot()["running"] == 1  # never more than max_concurrent
        w.finish.set()
    await asyncio.gather(first.task, *(w.task for w in waiters))
    assert log == ["first", "a", "b", "c"]
    assert q.snapshot() == {"running": 0, "waiting": 0}


async def test_one_slot_second_request_waits():
    q = ProviderQueue("claude", 1, 60.0)
    log: list[str] = []
    first = Held(q, "first", log)
    await first.entered.wait()
    second = Held(q, "second", log)
    await until(lambda: q.snapshot()["waiting"] == 1)
    assert log == ["first"]
    first.finish.set()
    await second.entered.wait()
    second.finish.set()
    await asyncio.gather(first.task, second.task)
    assert log == ["first", "second"]


async def test_two_slots_run_two_at_once():
    q = ProviderQueue("codex", 2, 60.0)
    log: list[str] = []
    a, b = Held(q, "a", log), Held(q, "b", log)
    await a.entered.wait()
    await b.entered.wait()
    c = Held(q, "c", log)
    await until(lambda: q.snapshot()["waiting"] == 1)
    assert q.snapshot() == {"running": 2, "waiting": 1}
    assert not c.entered.is_set()

    b.finish.set()
    await c.entered.wait()
    assert q.snapshot() == {"running": 2, "waiting": 0}
    a.finish.set()
    c.finish.set()
    await asyncio.gather(a.task, b.task, c.task)
    assert q.snapshot() == {"running": 0, "waiting": 0}


async def test_queue_timeout_is_busy_and_nothing_starts():
    q = ProviderQueue("agy", 1, 0.01)
    log: list[str] = []
    holder = Held(q, "holder", log)
    await holder.entered.wait()

    started = False
    with pytest.raises(TollfreeError) as caught:
        async with q.slot(300.0):
            started = True
    error = caught.value
    assert (error.type, error.status, error.should_retry) == ("busy", 503, True)
    assert error.retry_after_s == 1
    assert error.extra == {"provider": "agy"}
    assert not started
    assert q.snapshot() == {"running": 1, "waiting": 0}

    holder.finish.set()
    await holder.task
    assert q.snapshot() == {"running": 0, "waiting": 0}


async def test_wait_is_also_capped_by_the_run_deadline():
    q = ProviderQueue("claude", 1, 60.0)
    holder = Held(q, "holder", [])
    await holder.entered.wait()
    with pytest.raises(TollfreeError) as caught:
        async with q.slot(0.01):
            pass
    assert caught.value.type == "busy"
    holder.finish.set()
    await holder.task


async def test_cancel_while_waiting_leaves_queue_without_leak():
    q = ProviderQueue("claude", 1, 60.0)
    log: list[str] = []
    holder = Held(q, "holder", log)
    await holder.entered.wait()
    gone = Held(q, "gone", log)
    await until(lambda: q.snapshot()["waiting"] == 1)

    gone.task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await gone.task
    assert q.snapshot() == {"running": 1, "waiting": 0}

    later = Held(q, "later", log)
    await until(lambda: q.snapshot()["waiting"] == 1)
    holder.finish.set()
    await later.entered.wait()
    later.finish.set()
    await asyncio.gather(holder.task, later.task)
    assert log == ["holder", "later"]
    assert q.snapshot() == {"running": 0, "waiting": 0}


async def test_cancel_right_after_slot_handed_over_passes_it_on():
    q = ProviderQueue("claude", 1, 60.0)
    log: list[str] = []
    held = q.slot(300.0)
    await held.__aenter__()
    gone = Held(q, "gone", log)
    await until(lambda: q.snapshot()["waiting"] == 1)
    nxt = Held(q, "next", log)
    await until(lambda: q.snapshot()["waiting"] == 2)

    # Release hands the slot to `gone`; it is cancelled before it ever runs.
    await held.__aexit__(None, None, None)
    gone.task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await gone.task
    await nxt.entered.wait()
    nxt.finish.set()
    await nxt.task
    assert log == ["next"]
    assert q.snapshot() == {"running": 0, "waiting": 0}


async def test_cancel_while_running_releases_slot():
    q = ProviderQueue("claude", 1, 60.0)
    running = Held(q, "running", [])
    await running.entered.wait()
    running.task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running.task
    assert q.snapshot() == {"running": 0, "waiting": 0}
    async with q.slot(300.0):
        assert q.snapshot() == {"running": 1, "waiting": 0}


async def test_provider_error_releases_slot():
    q = ProviderQueue("claude", 1, 60.0)
    with pytest.raises(TollfreeError) as caught:
        async with q.slot(300.0):
            raise TollfreeError("provider_error", "crashed")
    assert caught.value.type == "provider_error"
    assert q.snapshot() == {"running": 0, "waiting": 0}
    with pytest.raises(RuntimeError):
        async with q.slot(300.0):
            raise RuntimeError("bug")
    assert q.snapshot() == {"running": 0, "waiting": 0}


async def test_remaining_deadline_shrinks_with_wait():
    now = [100.0]
    q = ProviderQueue("claude", 1, 60.0, clock=lambda: now[0])
    log: list[str] = []
    holder = Held(q, "holder", log)
    await holder.entered.wait()
    assert holder.remaining_s == 300.0  # no wait, full deadline

    waiter = Held(q, "waiter", log)
    await until(lambda: q.snapshot()["waiting"] == 1)
    now[0] = 130.0  # 30 s pass in the queue
    holder.finish.set()
    await waiter.entered.wait()
    assert waiter.remaining_s == 270.0
    waiter.finish.set()
    await asyncio.gather(holder.task, waiter.task)


async def test_queues_snapshot_for_health():
    settings = {
        "claude": ProviderSettings(stop_at_percent=80, max_concurrent=1, queue_timeout_s=60.0, timeout_s=300.0),
        "codex": ProviderSettings(stop_at_percent=80, max_concurrent=2, queue_timeout_s=60.0, timeout_s=300.0),
        "agy": ProviderSettings(stop_at_percent=None, max_concurrent=1, queue_timeout_s=60.0, timeout_s=600.0),
    }
    queues = Queues(settings)
    idle = {"running": 0, "waiting": 0}
    assert queues.snapshot() == {"claude": idle, "codex": idle, "agy": idle}
    assert queues["codex"].max_concurrent == 2

    holder = Held(queues["claude"], "holder", [])
    await holder.entered.wait()
    waiter = Held(queues["claude"], "waiter", [])
    await until(lambda: queues["claude"].snapshot()["waiting"] == 1)
    assert queues.snapshot() == {"claude": {"running": 1, "waiting": 1}, "codex": idle, "agy": idle}

    holder.finish.set()
    await waiter.entered.wait()
    waiter.finish.set()
    await asyncio.gather(holder.task, waiter.task)
    assert queues.snapshot() == {"claude": idle, "codex": idle, "agy": idle}


# ---------------------------------------------------------------- through the app

def _app(provider, queue_timeout_s=0.2):
    import copy
    from tollfree.app import create_app
    from tollfree.config import parse_config
    from tests.helpers import API_KEY, MODELS
    config = parse_config({
        "api_key_file": "unused", "models": copy.deepcopy(MODELS),
        "providers": {"claude": {"max_concurrent": 1, "queue_timeout_s": queue_timeout_s}},
    })
    return create_app(config, API_KEY, {"claude": provider}), config


def _client(app):
    import httpx
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


BODY = {"model": "claude/haiku-5-5", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]}


async def test_app_second_request_waits_then_gets_busy():
    from tests.helpers import API_KEY, StubProvider
    provider = StubProvider(hang=True)
    app, _ = _app(provider)
    async with _client(app) as client:
        first = asyncio.create_task(client.post("/v1/messages", headers={"x-api-key": API_KEY}, json=BODY))
        await until(lambda: len(provider.requests) == 1)
        async with asyncio.timeout(10):  # fail, not hang, if the request is never queued
            second = await client.post("/v1/messages", headers={"x-api-key": API_KEY}, json=BODY)
        health = (await client.get("/health", headers={"x-api-key": API_KEY})).json()["providers"]
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
    assert second.status_code == 503
    assert second.json()["error"]["type"] == "busy"
    assert second.headers["retry-after"] == "1"
    assert "x-should-retry" not in second.headers  # busy is the one retryable queue error
    assert len(provider.requests) == 1  # the second never reached the provider
    assert health["claude"]["queue"] == {"running": 1, "waiting": 0}
    assert health["codex"]["queue"] == {"running": 0, "waiting": 0}


async def test_app_provider_gets_what_is_left_of_the_deadline():
    from tests.helpers import API_KEY, StubProvider
    provider = StubProvider()
    app, config = _app(provider)
    async with _client(app) as client:
        response = await client.post("/v1/messages", headers={"x-api-key": API_KEY}, json=BODY)
    assert response.status_code == 200
    configured = config.models["claude/haiku-5-5"].timeout_s
    assert configured - 1 < provider.requests[0].model.timeout_s < configured


async def test_app_caller_gone_while_queued_never_starts():
    from tests.helpers import API_KEY, StubProvider
    provider = StubProvider(hang=True)
    app, _ = _app(provider, queue_timeout_s=30)
    async with _client(app) as client:
        first = asyncio.create_task(client.post("/v1/messages", headers={"x-api-key": API_KEY}, json=BODY))
        await until(lambda: len(provider.requests) == 1)
        second = asyncio.create_task(client.post("/v1/messages", headers={"x-api-key": API_KEY}, json=BODY))
        await until(lambda: app.state.queues.snapshot()["claude"]["waiting"] == 1)
        second.cancel()  # the caller goes away while queued
        await asyncio.gather(second, return_exceptions=True)
        assert app.state.queues.snapshot()["claude"] == {"running": 1, "waiting": 0}
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
    assert len(provider.requests) == 1
    assert app.state.queues.snapshot()["claude"] == {"running": 0, "waiting": 0}
