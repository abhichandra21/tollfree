"""Paid-usage guard and usage cutoff state machine.

State is kept per *scope*, not per provider: one provider can have several quota groups
(agy: "Gemini Models", "Claude and GPT models"). Claude uses one scope. A provider that reports
no usage at all (codex) registers its scope with reports_usage=False.

Every method is synchronous and never awaits, so in tollfree's single asyncio process each call
is atomic and no lock is needed.

Times are epoch seconds (the clock defaults to time.time), because vendors report reset times
as wall-clock instants.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from tollfree.errors import TollfreeError

# While the one request that takes a reading is in flight, others get 503 busy with this hint.
BUSY_RETRY_AFTER_S = 5
# While a cutoff blocks, one request at most this often takes a fresh reading, because a reading
# only arrives with a call: a plan reset by hand (claude.ai's "Reset for free") is otherwise unseen.
RESERVE_PROBE_INTERVAL_S = 300


@dataclass(frozen=True)
class Window:
    name: str  # vendor's window name, for example "five_hour"
    percent: float  # 0-100; can exceed 100 if the vendor reports it
    resets_at: float | None  # epoch seconds; None when the vendor did not say


@dataclass(frozen=True)
class UsageReading:
    windows: tuple[Window, ...]
    using_overage: bool | None  # None: the vendor did not say
    read_at: float  # epoch seconds

    @property
    def percent(self) -> float | None:
        """The percent that counts: the highest across windows."""
        return max((w.percent for w in self.windows), default=None)


@dataclass
class _Scope:
    provider: str
    stop_at_percent: float | None
    reports_usage: bool
    reading: UsageReading | None = None
    overage: bool = False
    overage_until: float | None = None  # None with overage=True: no reset time known, blocked until restart
    probing: bool = False
    reserve_probe_at: float | None = None  # when the last probe while blocked by the cutoff started


class Call:
    """One admitted request. Use as a context manager so the probe slot is always released."""

    def __init__(self, guard: Guard, scope: str, probe: bool):
        self._guard = guard
        self.scope = scope
        self.probe = probe  # True: this request is the single one taking a reading

    def record(self, reading: UsageReading | None) -> None:
        """Record what this call's output said. Raises 402 billing if the call used overage."""
        if reading is None:
            return
        self._guard.record(self.scope, reading)
        if reading.using_overage:
            raise TollfreeError(
                "billing",
                f"{self.scope}: the call used paid overage or credits; reply discarded, "
                f"{self.scope} is blocked until the window resets",
                extra=self._guard._block_extra(self.scope),
            )

    def __enter__(self) -> Call:
        return self

    def __exit__(self, *exc: object) -> None:
        if self.probe:
            self._guard._scopes[self.scope].probing = False
            self.probe = False


class Guard:
    def __init__(self, clock: Callable[[], float] = time.time):
        self._clock = clock
        self._scopes: dict[str, _Scope] = {}

    def add_scope(self, scope: str, *, provider: str, stop_at_percent: float | None, reports_usage: bool = True) -> None:
        if scope in self._scopes:
            raise ValueError(f"guard scope {scope!r} already exists")
        self._scopes[scope] = _Scope(provider, stop_at_percent, reports_usage)

    def __contains__(self, scope: str) -> bool:
        return scope in self._scopes

    def admit(self, scope: str) -> Call:
        """Let a request start, or raise 402 billing, 429 usage_reserve or 503 busy."""
        s = self._scopes[scope]
        now = self._clock()
        status, blocking = self._state(s, now)
        if status == "billing":
            raise TollfreeError(
                "billing",
                f"{scope}: blocked because a call used paid overage or credits; "
                f"opens again when the window resets ({_iso(s.overage_until) or 'reset time unknown'})",
                retry_after_s=_retry_after(s.overage_until, now),
                extra=self._block_extra(scope),
            )
        if status == "usage_reserve":
            last = max(s.reading.read_at, s.reserve_probe_at or 0)
            if not s.probing and now - last >= RESERVE_PROBE_INTERVAL_S:
                # Its reading lifts the block or keeps it; until then the others stay blocked.
                s.probing = True
                s.reserve_probe_at = now
                return Call(self, scope, True)
            percent = max(w.percent for w in blocking)
            until = _latest_reset(blocking)
            raise TollfreeError(
                "usage_reserve",
                f"{scope}: plan usage is {percent:g}%, at or above tollfree's cutoff of {s.stop_at_percent:g}%; "
                f"opens again at {_iso(until) or 'an unknown reset time'}",
                retry_after_s=_retry_after(until, now),
                extra={
                    "scope": scope,
                    "percent": percent,
                    "stop_at_percent": s.stop_at_percent,
                    "resets_at": _iso(until),
                    "window": max(blocking, key=lambda w: w.percent).name,
                },
            )
        probe = status in ("no_reading", "stale") and self._gated(s)
        if probe:
            if s.probing:
                raise TollfreeError(
                    "busy",
                    f"{scope}: waiting for a usage reading; one request at a time until it arrives",
                    retry_after_s=BUSY_RETRY_AFTER_S,
                    extra={"scope": scope},
                )
            s.probing = True
        return Call(self, scope, probe)

    def record(self, scope: str, reading: UsageReading) -> None:
        """Store a reading (from a call's output, or from a usage command such as `agy usage --json`)."""
        s = self._scopes[scope]
        if reading.windows:
            s.reading = reading
        if reading.using_overage:
            s.overage = True
            s.overage_until = _overage_reset(reading)

    def snapshot(self, provider: str | None = None) -> dict[str, dict[str, Any]]:
        """Read-only state per scope, for the /health `usage` field."""
        now = self._clock()
        out = {}
        for name, s in self._scopes.items():
            if provider is not None and s.provider != provider:
                continue
            status, blocking = self._state(s, now)
            if status == "billing":
                blocked_until = _iso(s.overage_until)
            elif status == "usage_reserve":
                blocked_until = _iso(_latest_reset(blocking))
            else:
                blocked_until = None
            reading = s.reading
            out[name] = {
                "provider": s.provider,
                # ok | stale (a window reset; next request takes a fresh reading) | no_reading | usage_reserve | billing
                "status": status,
                "blocked": status in ("billing", "usage_reserve"),
                "blocked_until": blocked_until,
                "stop_at_percent": s.stop_at_percent,
                "cutoff_active": s.stop_at_percent is not None and reading is not None,
                "percent": reading.percent if reading else None,
                "read_at": _iso(reading.read_at) if reading else None,
                "using_overage": reading.using_overage if reading else None,
                "windows": {
                    w.name: {"percent": w.percent, "resets_at": _iso(w.resets_at)} for w in reading.windows
                } if reading else {},
            }
        return out

    def _state(self, s: _Scope, now: float) -> tuple[str, list[Window]]:
        if s.overage and (s.overage_until is None or now < s.overage_until):
            return "billing", []
        if s.reading is None:
            return "no_reading", []
        if s.stop_at_percent is not None:
            blocking = [
                w for w in s.reading.windows
                if w.percent >= s.stop_at_percent and (w.resets_at is None or now < w.resets_at)
            ]
            if blocking:
                return "usage_reserve", blocking
        if any(w.resets_at is not None and now >= w.resets_at for w in s.reading.windows):
            return "stale", []
        return "ok", []

    @staticmethod
    def _gated(s: _Scope) -> bool:
        """One request at a time until a reading arrives, only where a cutoff can act on that reading."""
        return s.stop_at_percent is not None and s.reports_usage

    def _block_extra(self, scope: str) -> dict[str, Any]:
        s = self._scopes[scope]
        return {"scope": scope, "resets_at": _iso(s.overage_until)}


def parse_claude_rate_limit(event: dict, read_at: float) -> UsageReading | None:
    """A Claude stream-json `rate_limit_event` as a reading; None if it carries no usage.

    Checked against Claude Code 2.1.335: rate_limit_info.unifiedWindows.<name>.utilization is a
    0-1 fraction and resetsAt is epoch seconds; rate_limit_info.isUsingOverage is a bool.
    """
    if not isinstance(event, dict) or event.get("type") != "rate_limit_event":
        return None
    info = event.get("rate_limit_info")
    if not isinstance(info, dict):
        return None
    windows = []
    unified = info.get("unifiedWindows")
    if isinstance(unified, dict):
        for name, window in unified.items():
            if not isinstance(window, dict) or not _is_number(window.get("utilization")):
                continue
            resets = window.get("resetsAt")
            # round(): 0.57 * 100 is 56.99999999999999, which would slip under a cutoff of 57.
            windows.append(Window(name, round(window["utilization"] * 100, 2), float(resets) if _is_number(resets) else None))
    overage = info.get("isUsingOverage")
    overage = overage if isinstance(overage, bool) else None
    if not windows and overage is not True:
        return None
    return UsageReading(tuple(windows), overage, read_at)


def _overage_reset(reading: UsageReading) -> float | None:
    """Overage means a window is used up: block until the fullest window resets (ties: the later one)."""
    if not reading.windows:
        return None
    fullest = max(reading.windows, key=lambda w: (w.percent, math.inf if w.resets_at is None else w.resets_at))
    return fullest.resets_at


def _latest_reset(windows: list[Window]) -> float | None:
    if any(w.resets_at is None for w in windows):
        return None
    return max(w.resets_at for w in windows)


def _retry_after(until: float | None, now: float) -> int | None:
    return None if until is None else max(1, math.ceil(until - now))


def _iso(epoch_s: float | None) -> str | None:
    return None if epoch_s is None else datetime.fromtimestamp(epoch_s, timezone.utc).isoformat()


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
