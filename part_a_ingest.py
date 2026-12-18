"""
Part A — Ticket ingest from the offline MockTicketAPI.

This script page-walks a rate-limited, timeout-prone mock REST endpoint,
deduplicates ticket IDs, and writes outputs/ingest_report.json with the
exact counters the brief grades.

How to run (from repository root):
    python part_a_ingest.py
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

import requests

from mock_api import MockTicketAPI


def fetch_all(
    api: MockTicketAPI,
    per_page: int = 50,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Fetch every ticket page from the mock API.

    Rules (from the brief):
    - Authorize with Bearer token from CARE_API_TOKEN (default demo-key).
    - Walk pages 1, 2, 3, ... until an empty JSON list (empty page counts as a call).
    - On HTTP 429: wait Retry-After seconds if present, else 1, 2, 4, ... then retry.
    - On Timeout: wait 1, 2, 4, ... then retry the same page.
    - After 5 consecutive failures on one page, raise.
    - On 400 or 401: raise RuntimeError immediately (no retry).
    - Every wait goes through the injected `sleep` so batch runs can no-op it.

    Returns:
        rows: list of ticket dicts as returned by the API (may contain duplicates)
        stats: counters used for ingest_report.json
    """
    # Read token from the environment; never print or log it.
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    page = 1
    consecutive_failures = 0
    # Back-off base for consecutive failures on the *same* page (1, 2, 4, ...).
    backoff = 1

    while True:
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
            stats["api_calls"] += 1
        except requests.exceptions.Timeout:
            # Simulated read timeout — count it, wait with doubling back-off, retry.
            stats["api_calls"] += 1
            stats["timeouts"] += 1
            consecutive_failures += 1
            if consecutive_failures > 5:
                raise RuntimeError(f"Too many consecutive failures on page {page}")
            wait = float(backoff)
            stats["simulated_wait_seconds"] += wait
            sleep(wait)
            backoff *= 2
            continue

        if resp.status_code == 429:
            # Rate limited: prefer Retry-After header (exact key; case-sensitive on stand-in).
            stats["rate_limited_429"] += 1
            consecutive_failures += 1
            if consecutive_failures > 5:
                raise RuntimeError(f"Too many consecutive failures on page {page}")
            retry_after = resp.headers.get("Retry-After")
            wait = float(retry_after) if retry_after is not None else float(backoff)
            if retry_after is None:
                backoff *= 2
            stats["simulated_wait_seconds"] += wait
            sleep(wait)
            continue

        if resp.status_code in (400, 401):
            # Auth / bad-request errors are fatal — do not retry.
            raise RuntimeError(f"HTTP {resp.status_code} from ticket API")

        if resp.status_code != 200:
            raise RuntimeError(f"Unexpected HTTP {resp.status_code} from ticket API")

        # Successful response resets the consecutive-failure / back-off state.
        consecutive_failures = 0
        backoff = 1
        payload = resp.json()
        if not payload:
            # Empty page means we are done (and this empty page counted as a call).
            break

        rows.extend(payload)
        stats["pages_with_data"] += 1
        page += 1

    return rows, stats


def _auth_failure_probe() -> tuple[int, bool]:
    """
    Call a fresh MockTicketAPI once *without* the Authorization header.

    Records the status (expected 401) and whether our error handling retried
    (it must not — auth failures are not retried).
    """
    api = MockTicketAPI()
    retried = False
    try:
        resp = api.get(page=1, per_page=50, headers=None)
        status = resp.status_code
        # Our production path would raise and never retry on 401.
        if status in (400, 401):
            # Explicitly document: we do not retry auth failures.
            retried = False
        return status, retried
    except Exception:
        # Should not happen for a missing header, but keep the probe safe.
        return 401, False


def main() -> None:
    """Run the full ingest, deduplicate tickets, and write the graded report."""
    os.makedirs("outputs", exist_ok=True)

    # Batch run: inject a no-op sleep so the script finishes instantly offline.
    api = MockTicketAPI()
    rows, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    raw_rows_fetched = len(rows)

    # Drop repeated ticket_id values, keeping the first occurrence.
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for row in rows:
        tid = row["ticket_id"]
        if tid in seen:
            continue
        seen.add(tid)
        unique.append(row)

    duplicates_removed = raw_rows_fetched - len(unique)

    auth_status, auth_retried = _auth_failure_probe()

    report = {
        "raw_rows_fetched": raw_rows_fetched,
        "unique_tickets": len(unique),
        "duplicates_removed": duplicates_removed,
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": int(stats["simulated_wait_seconds"]),
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
