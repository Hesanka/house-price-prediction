"""Deliver prediction / feedback / request events over HTTPS to the Vercel dashboard.

Delivery runs on a small background thread pool so the user never waits for the
dashboard. Set REQUIRE_TELEMETRY=1 to make missing configuration a hard error at start-up.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor

import httpx

log = logging.getLogger("telemetry")
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="telemetry")


def configured() -> bool:
    return bool(os.getenv("TELEMETRY_URL") and os.getenv("TELEMETRY_TOKEN"))


def check_config() -> None:
    if os.getenv("REQUIRE_TELEMETRY") == "1" and not configured():
        raise RuntimeError("REQUIRE_TELEMETRY=1 but TELEMETRY_URL / TELEMETRY_TOKEN are missing")


def _post(event: dict) -> bool:
    url, token = os.getenv("TELEMETRY_URL"), os.getenv("TELEMETRY_TOKEN")
    if not (url and token):
        return False
    for attempt in range(2):
        try:
            r = httpx.post(url, json=event, timeout=8, headers={"Authorization": f"Bearer {token}"})
            if r.status_code < 300:
                return True
            if r.status_code in (400, 401, 409, 413, 422):
                log.warning("telemetry rejected (%s): %s", r.status_code, r.text[:200])
                return False
        except httpx.HTTPError as exc:
            log.warning("telemetry attempt %d failed: %s", attempt + 1, exc)
    return False


def deliver(event: dict, wait: bool = False) -> bool:
    """Send an event. With wait=True block and return success (used for feedback)."""
    if wait:
        return _post(event)
    _pool.submit(_post, event)
    return True
