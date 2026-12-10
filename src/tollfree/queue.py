"""Per-provider concurrency limit and FIFO wait queue.

A request takes a slot before its CLI starts and gives it back when the CLI is done, however it
ends: result, TollfreeError, or cancellation because the caller disconnected. A request that waits
longer than `queue_timeout_s` gets 503 `busy` without starting. Time spent waiting comes off the
run deadline; `slot()` hands the caller the seconds left so the provider can pass them on.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from tollfree.config import ProviderSettings
from tollfree.errors import TollfreeError


class ProviderQueue:
    def __init__(
        self,
        provider: str,
        max_concurrent: int,
        queue_timeout_s: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.provider = provider
        self.max_concurrent = max_concurrent
        self.queue_timeout_s = queue_timeout_s
        self._clock = clock
        self._running = 0
        # One future per waiting request, oldest first. A slot is handed over by setting its result.
        self._waiters: deque[asyncio.Future[None]] = deque()

    @asynccontextmanager
    async def slot(self, run_timeout_s: float) -> AsyncIterator[float]:
        """Wait for a slot, then yield the seconds left of the run deadline `run_timeout_s`.

        The deadline starts when slot() is called, so queue wait counts against it. Raises
        TollfreeError `busy` if no slot frees up within queue_timeout_s, or before the deadline.
        """
        deadline = self._clock() + run_timeout_s
        await self._acquire(min(self.queue_timeout_s, run_timeout_s))
        try:
            yield deadline - self._clock()
        finally:
            self._release()

    def snapshot(self) -> dict[str, int]:
        return {"running": self._running, "waiting": len(self._waiters)}

    async def _acquire(self, wait_s: float) -> None:
        if self._running < self.max_concurrent and not self._waiters:
            self._running += 1
            return
        waiter = asyncio.get_running_loop().create_future()
        self._waiters.append(waiter)
        try:
            async with asyncio.timeout(wait_s):
                await waiter
        except BaseException as exc:
            if waiter.done() and not waiter.cancelled():
                # The slot was handed over just as we gave up; pass it on.
                self._release()
            elif waiter in self._waiters:
                self._waiters.remove(waiter)
            if isinstance(exc, TimeoutError):
                raise TollfreeError(
                    "busy",
                    f"provider {self.provider} is busy: no free slot within {wait_s:g} s",
                    retry_after_s=math.ceil(self.queue_timeout_s),
                    extra={"provider": self.provider},
                ) from exc
            raise

    def _release(self) -> None:
        # Hand the slot to the oldest waiter still waiting; the running count stays the same.
        while self._waiters:
            waiter = self._waiters.popleft()
            if not waiter.done():
                waiter.set_result(None)
                return
        self._running -= 1


class Queues:
    """One ProviderQueue per configured provider."""

    def __init__(self, providers: dict[str, ProviderSettings], *, clock: Callable[[], float] = time.monotonic):
        self._queues = {
            name: ProviderQueue(name, s.max_concurrent, s.queue_timeout_s, clock=clock)
            for name, s in providers.items()
        }

    def __getitem__(self, provider: str) -> ProviderQueue:
        return self._queues[provider]

    def snapshot(self) -> dict[str, dict[str, int]]:
        """{provider: {"running": n, "waiting": n}} for GET /health."""
        return {name: q.snapshot() for name, q in self._queues.items()}
