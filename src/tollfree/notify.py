"""Tell the owner that the daily smoke test failed, through Pushover.

The keys come from the environment (PUSHOVER_USER, PUSHOVER_TOKEN); the systemd unit loads them
from ~/.config/tollfree/pushover.env. Key values are never printed or logged.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping

log = logging.getLogger("tollfree.notify")

PUSHOVER_URL = "https://api.pushover.net/1/messages.json"
TITLE = "tollfree smoke failed"
# Pushover's limit on the message text.
MAX_MESSAGE_CHARS = 1024


def send_failure(
    summary: str,
    *,
    url: str = PUSHOVER_URL,
    environ: Mapping[str, str] = os.environ,
    timeout_s: float = 10.0,
) -> bool:
    """Send `summary` as a Pushover notification. Return True only if Pushover accepted it.

    `summary` must name providers and checks only, never prompt or reply text.
    """
    user = environ.get("PUSHOVER_USER", "").strip()
    token = environ.get("PUSHOVER_TOKEN", "").strip()
    if not user or not token:
        missing = [name for name, value in (("PUSHOVER_USER", user), ("PUSHOVER_TOKEN", token)) if not value]
        log.error("Pushover notification not sent: %s not set (expected from ~/.config/tollfree/pushover.env)",
                  " and ".join(missing))
        return False

    def scrub(text: str) -> str:
        return text.replace(token, "<token>").replace(user, "<user>")

    data = urllib.parse.urlencode({
        "token": token,
        "user": user,
        "title": TITLE,
        "message": summary[:MAX_MESSAGE_CHARS],
    }).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, method="POST"), timeout=timeout_s) as resp:
            body = resp.read()
    except urllib.error.HTTPError as exc:
        log.error("Pushover notification not sent: HTTP %s %s", exc.code, scrub(_errors(exc.read())))
        return False
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        log.error("Pushover notification not sent: %s", scrub(str(reason)))
        return False
    try:
        accepted = json.loads(body).get("status") == 1
    except (ValueError, AttributeError):
        accepted = False
    if not accepted:
        log.error("Pushover notification not sent: unexpected response %s", scrub(_errors(body)))
        return False
    log.info("Pushover notification sent")
    return True


def _errors(body: bytes) -> str:
    """Pushover's `errors` list from a response body, or a short slice of the body."""
    try:
        errors = json.loads(body).get("errors")
    except (ValueError, AttributeError):
        errors = None
    if isinstance(errors, list):
        return "; ".join(str(e) for e in errors)
    return body[:200].decode(errors="replace")
