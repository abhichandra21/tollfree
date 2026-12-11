"""Guard and cutoff state machine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tollfree.errors import TollfreeError
from tollfree.guard import (
    BUSY_RETRY_AFTER_S, RESERVE_PROBE_INTERVAL_S, Guard, UsageReading, Window, parse_claude_rate_limit,
)

FIXTURES = Path(__file__).parent / "fixtures" / "claude" / "2.1.335"
T0 = 1_796_830_000.0  # 2026-12-09, before the fixture's reset times
HOUR = 3600.0


class Clock:
    def __init__(self, now: float = T0):
        self.now = now

    def __call__(self) -> float:
        return self.now


def reading(*windows: tuple[str, float, float | None], overage: bool | None = False, at: float = T0) -> UsageReading:
    return UsageReading(tuple(Window(n, p, r) for n, p, r in windows), overage, at)


def make(stop: float | None = 80, reports_usage: bool = True) -> tuple[Guard, Clock]:
    clock = Clock()
    guard = Guard(clock)
    guard.add_scope("claude", provider="claude", stop_at_percent=stop, reports_usage=reports_usage)
    return guard, clock


def with_reading(r: UsageReading, stop: float | None = 80) -> tuple[Guard, Clock]:
    guard, clock = make(stop)
    guard.record("claude", r)
    return guard, clock


def error_of(guard: Guard, scope: str = "claude") -> TollfreeError:
    with pytest.raises(TollfreeError) as info:
        guard.admit(scope)
    return info.value


# ---------------------------------------------------------------- thresholds


def test_below_threshold_is_allowed():
    guard, _ = with_reading(reading(("five_hour", 79.99, T0 + HOUR)))
    with guard.admit("claude") as call:
        assert not call.probe


def test_exactly_at_threshold_blocks_with_usage_reserve():
    guard, _ = with_reading(reading(("five_hour", 80.0, T0 + HOUR)))
    error = error_of(guard)
    assert (error.status, error.type, error.should_retry) == (429, "usage_reserve", False)
    assert error.retry_after_s == 3600
    assert error.extra["percent"] == 80.0
    assert error.extra["resets_at"] == "2026-12-09T16:26:40+00:00"
    assert error.extra["window"] == "five_hour"


def test_highest_window_counts_and_block_lasts_until_its_reset():
    week_reset = T0 + 72 * HOUR
    guard, clock = with_reading(reading(("five_hour", 10.0, T0 + HOUR), ("seven_day", 91.0, week_reset)))
    error = error_of(guard)
    assert error.extra["percent"] == 91.0
    assert error.extra["window"] == "seven_day"
    assert error.retry_after_s == 72 * 3600
    clock.now = T0 + 2 * HOUR  # the 5-hour window reset; the weekly one still blocks
    with guard.admit("claude") as probe:  # the reading is old, so one request takes a fresh one
        assert probe.probe
        assert error_of(guard).type == "usage_reserve"


def test_two_windows_over_threshold_block_until_the_later_reset():
    guard, clock = with_reading(reading(("five_hour", 85.0, T0 + HOUR), ("seven_day", 82.0, T0 + 5 * HOUR)))
    assert error_of(guard).retry_after_s == 5 * 3600
    clock.now = T0 + 2 * HOUR
    with guard.admit("claude") as probe:  # the reading is old, so one request takes a fresh one
        assert probe.probe
        assert error_of(guard).extra["window"] == "seven_day"


def test_vendor_rounding_does_not_slip_under_threshold():
    event = {"type": "rate_limit_event", "rate_limit_info": {"unifiedWindows": {"w": {"utilization": 0.57, "resetsAt": T0 + HOUR}}}}
    guard, _ = with_reading(parse_claude_rate_limit(event, T0), stop=57)
    assert error_of(guard).type == "usage_reserve"


# ---------------------------------------------------------------- reset


def test_reset_clears_block_and_lets_one_request_take_a_fresh_reading():
    guard, clock = with_reading(reading(("five_hour", 95.0, T0 + HOUR)))
    clock.now = T0 + HOUR  # exactly at the reset time counts as reset
    probe = guard.admit("claude")
    assert probe.probe
    assert guard.snapshot()["claude"]["status"] == "stale"
    second = error_of(guard)
    assert (second.status, second.type, second.should_retry) == (503, "busy", True)
    with probe:
        probe.record(reading(("five_hour", 3.0, T0 + 6 * HOUR), at=clock.now))
    with guard.admit("claude") as call:
        assert not call.probe


def test_fresh_reading_still_over_threshold_blocks_again():
    guard, clock = with_reading(reading(("five_hour", 95.0, T0 + HOUR)))
    clock.now = T0 + HOUR + 1
    with guard.admit("claude") as probe:
        probe.record(reading(("five_hour", 81.0, T0 + 6 * HOUR), at=clock.now))
    assert error_of(guard).type == "usage_reserve"


def test_probe_that_gets_no_reading_frees_the_slot_for_the_next_request():
    guard, clock = with_reading(reading(("five_hour", 95.0, T0 + HOUR)))
    clock.now = T0 + 2 * HOUR
    with pytest.raises(RuntimeError):
        with guard.admit("claude") as probe:
            probe.record(None)  # the CLI printed no rate_limit_event
            raise RuntimeError("the call failed")
    with guard.admit("claude") as call:
        assert call.probe


# ---------------------------------------------------------------- probe while blocked


def test_blocked_scope_lets_one_probe_through_each_interval_and_a_reset_plan_lifts_the_block():
    guard, clock = with_reading(reading(("five_hour", 80.0, T0 + 5 * HOUR)))
    clock.now = T0 + RESERVE_PROBE_INTERVAL_S - 1
    assert error_of(guard).type == "usage_reserve"
    clock.now = T0 + RESERVE_PROBE_INTERVAL_S
    probe = guard.admit("claude")
    assert probe.probe
    assert error_of(guard).type == "usage_reserve"  # one probe at a time; the rest stay blocked
    with probe:
        probe.record(reading(("five_hour", 0.0, T0 + 5 * HOUR), at=clock.now))  # the plan was reset by hand
    with guard.admit("claude") as call:
        assert not call.probe


def test_probe_still_over_the_cutoff_keeps_the_block_for_another_interval():
    guard, clock = with_reading(reading(("five_hour", 80.0, T0 + 5 * HOUR)))
    clock.now = T0 + RESERVE_PROBE_INTERVAL_S
    with guard.admit("claude") as probe:
        probe.record(reading(("five_hour", 82.0, T0 + 5 * HOUR), at=clock.now))
    clock.now += RESERVE_PROBE_INTERVAL_S - 1
    assert error_of(guard).type == "usage_reserve"
    clock.now += 1
    with guard.admit("claude") as call:
        assert call.probe


def test_probe_that_gets_no_reading_while_blocked_waits_a_full_interval():
    guard, clock = with_reading(reading(("five_hour", 80.0, T0 + 5 * HOUR)))
    clock.now = T0 + RESERVE_PROBE_INTERVAL_S
    with guard.admit("claude") as probe:
        probe.record(None)  # the CLI printed no rate_limit_event
    assert error_of(guard).type == "usage_reserve"
    clock.now += RESERVE_PROBE_INTERVAL_S
    with guard.admit("claude") as call:
        assert call.probe


def test_billing_block_lets_no_probe_through():
    guard, clock = make()
    guard.record("claude", reading(("five_hour", 100.0, T0 + 5 * HOUR), overage=True))
    clock.now = T0 + 10 * RESERVE_PROBE_INTERVAL_S
    assert error_of(guard).type == "billing"


# ---------------------------------------------------------------- unknown state at startup


def test_unknown_state_allows_one_request_and_second_concurrent_gets_busy():
    guard, _ = make()
    first = guard.admit("claude")
    assert first.probe
    error = error_of(guard)
    assert (error.status, error.type, error.retry_after_s) == (503, "busy", BUSY_RETRY_AFTER_S)
    first.__exit__(None, None, None)
    with guard.admit("claude") as call:
        assert call.probe  # still no reading, so this one is the probe


def test_once_a_reading_arrives_others_run_while_the_probe_is_still_in_flight():
    guard, _ = make()
    with guard.admit("claude") as probe:
        probe.record(reading(("five_hour", 15.0, T0 + HOUR)))
        with guard.admit("claude") as other:
            assert not other.probe


def test_never_read_scope_says_no_reading_and_is_not_zero():
    guard, _ = make()
    snap = guard.snapshot()["claude"]
    assert snap["status"] == "no_reading"
    assert snap["percent"] is None
    assert snap["cutoff_active"] is False
    assert snap["blocked"] is False


def test_scope_that_reports_no_usage_is_never_gated():
    guard, _ = make(reports_usage=False)
    with guard.admit("claude") as a, guard.admit("claude") as b:
        assert not a.probe and not b.probe
    snap = guard.snapshot()["claude"]
    assert (snap["status"], snap["percent"], snap["cutoff_active"]) == ("no_reading", None, False)


# ---------------------------------------------------------------- null cutoff


def test_null_cutoff_never_blocks_and_never_gates():
    guard, _ = make(stop=None)
    with guard.admit("claude") as a, guard.admit("claude") as b:
        assert not a.probe and not b.probe
        a.record(reading(("five_hour", 100.0, T0 + HOUR)))
    with guard.admit("claude"):
        pass
    snap = guard.snapshot()["claude"]
    assert (snap["status"], snap["blocked"], snap["cutoff_active"], snap["percent"]) == ("ok", False, False, 100.0)


# ---------------------------------------------------------------- overage


def test_overage_fails_the_call_with_billing_and_blocks_until_reset():
    guard, clock = make()
    with guard.admit("claude") as call:
        with pytest.raises(TollfreeError) as info:
            call.record(reading(("five_hour", 100.0, T0 + HOUR), ("seven_day", 40.0, T0 + 50 * HOUR), overage=True))
    assert (info.value.status, info.value.type, info.value.should_retry) == (402, "billing", False)

    blocked = error_of(guard)
    assert blocked.type == "billing"
    assert blocked.retry_after_s == 3600
    assert guard.snapshot()["claude"]["status"] == "billing"
    assert guard.snapshot()["claude"]["blocked_until"] == "2026-12-09T16:26:40+00:00"

    clock.now = T0 + HOUR
    with guard.admit("claude") as probe:
        assert probe.probe  # the reading is stale; one request takes a fresh one


def test_overage_blocks_even_with_cutoff_off():
    guard, _ = make(stop=None)
    with guard.admit("claude") as call, pytest.raises(TollfreeError):
        call.record(reading(("five_hour", 100.0, T0 + HOUR), overage=True))
    assert error_of(guard).type == "billing"


def test_overage_with_no_windows_blocks_with_unknown_reset():
    guard, clock = make()
    guard.record("claude", reading(overage=True))
    clock.now = T0 + 1000 * HOUR
    error = error_of(guard)
    assert error.type == "billing"
    assert error.retry_after_s is None


def test_unknown_overage_does_not_block():
    guard, _ = make()
    with guard.admit("claude") as call:
        call.record(reading(("five_hour", 10.0, T0 + HOUR), overage=None))
    with guard.admit("claude"):
        pass


# ---------------------------------------------------------------- scopes and snapshot


def test_scopes_are_independent_and_snapshot_filters_by_provider():
    guard = Guard(Clock())
    guard.add_scope("agy/gemini", provider="agy", stop_at_percent=80)
    guard.add_scope("agy/claude-gpt", provider="agy", stop_at_percent=80)
    guard.add_scope("claude", provider="claude", stop_at_percent=80)
    guard.record("agy/gemini", reading(("daily", 90.0, T0 + HOUR)))
    guard.record("agy/claude-gpt", reading(("daily", 10.0, T0 + HOUR)))
    assert error_of(guard, "agy/gemini").type == "usage_reserve"
    with guard.admit("agy/claude-gpt"):
        pass
    assert set(guard.snapshot("agy")) == {"agy/gemini", "agy/claude-gpt"}


def test_snapshot_of_a_blocked_scope():
    guard, _ = with_reading(reading(("five_hour", 15.0, T0 + HOUR), ("seven_day", 85.0, T0 + 10 * HOUR)))
    assert guard.snapshot()["claude"] == {
        "provider": "claude",
        "status": "usage_reserve",
        "blocked": True,
        "blocked_until": "2026-12-10T01:26:40+00:00",
        "stop_at_percent": 80,
        "cutoff_active": True,
        "percent": 85.0,
        "read_at": "2026-12-09T15:26:40+00:00",
        "using_overage": False,
        "windows": {
            "five_hour": {"percent": 15.0, "resets_at": "2026-12-09T16:26:40+00:00"},
            "seven_day": {"percent": 85.0, "resets_at": "2026-12-10T01:26:40+00:00"},
        },
    }


# ---------------------------------------------------------------- claude rate_limit_event parser


def _fixture_events(name: str) -> list[dict]:
    return [json.loads(line) for line in (FIXTURES / name).read_text().splitlines() if line.strip()]


def test_parses_recorded_rate_limit_event():
    event = next(e for e in _fixture_events("plain.jsonl") if e["type"] == "rate_limit_event")
    r = parse_claude_rate_limit(event, T0)
    assert r == UsageReading(
        windows=(Window("five_hour", 15.0, 1796841000.0), Window("seven_day", 16.0, 1797145200.0)),
        using_overage=False,
        read_at=T0,
    )
    assert r.percent == 16.0


def test_parses_overage_event():
    event = {"type": "rate_limit_event", "rate_limit_info": {
        "status": "allowed_warning", "isUsingOverage": True, "overageStatus": "allowed",
        "unifiedWindows": {"five_hour": {"utilization": 1.0, "resetsAt": 1796841000, "status": "rejected"}},
    }}
    r = parse_claude_rate_limit(event, T0)
    assert r.using_overage is True
    assert r.windows == (Window("five_hour", 100.0, 1796841000.0),)


def test_parser_missing_fields():
    def rl(info):
        return parse_claude_rate_limit({"type": "rate_limit_event", "rate_limit_info": info}, T0)

    assert parse_claude_rate_limit({"type": "assistant"}, T0) is None
    assert parse_claude_rate_limit({"type": "rate_limit_event"}, T0) is None
    assert rl({"status": "allowed", "isUsingOverage": False}) is None  # no windows, nothing to read
    no_flag = rl({"unifiedWindows": {"five_hour": {"utilization": 0.2}}})
    assert no_flag.using_overage is None
    assert no_flag.windows == (Window("five_hour", 20.0, None),)
    skipped = rl({"unifiedWindows": {"five_hour": {"resetsAt": 1}, "seven_day": {"utilization": 0.3, "resetsAt": "soon"}}})
    assert skipped.windows == (Window("seven_day", 30.0, None),)
    assert rl({"unifiedWindows": {"w": {"utilization": True}}}) is None
    overage_only = rl({"isUsingOverage": True})
    assert (overage_only.windows, overage_only.using_overage) == ((), True)
