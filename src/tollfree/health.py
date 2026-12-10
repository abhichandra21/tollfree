"""GET /health report. Makes no model calls.

`usage` comes from the guard, `queue` from the queues, `installed` and `login` from each CLI's
`--version` and status command, `last_success_at` and `last_error` from the app's request outcomes.
Providers not registered in this build keep placeholders. Blocking: run it in a thread.
"""

from __future__ import annotations

import shutil

from tollfree import PROVIDERS
from tollfree.guard import Guard


def health_report(
    guard: Guard | None = None,
    queue_snapshot: dict | None = None,
    providers: dict | None = None,
    outcomes: dict | None = None,
) -> dict:
    """`outcomes` is {provider: {"last_success_at": iso, "last_error": {"type": str, "at": iso}}}."""
    providers = providers or {}
    outcomes = outcomes or {}
    report = {}
    for name in PROVIDERS:
        provider = providers.get(name)
        outcome = outcomes.get(name, {})
        report[name] = {
            "installed": None,  # {"found": bool, "version": str | None}
            "login": "unknown",  # subscription | api_key | logged_out | unknown
            "last_success_at": outcome.get("last_success_at"),
            "last_error": outcome.get("last_error"),
            "usage": (guard.snapshot(name) or None) if guard else None,  # per scope
            "queue": (queue_snapshot or {}).get(name),  # {"running": n, "waiting": n}
        }
        if provider is not None:
            found = shutil.which(provider.binary) is not None
            report[name]["installed"] = {"found": found, "version": provider.version() if found else None}
            report[name]["login"] = provider.login_state() if found else "unknown"
    return {"providers": report}
