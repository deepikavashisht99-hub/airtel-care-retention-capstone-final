"""
Part E3 — Input guard rails and a simple sliding-window rate limiter.

guard(text) returns the first matching decision in the required order.
RateLimiter.allow(timestamp) enforces max_calls in a half-open window.

How to run:
    python guards.py
"""

from __future__ import annotations

import os
import re

import pandas as pd

# Keywords that trigger blocked_keyword (matched on lower-cased text).
BLOCKED_PHRASES = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)


def guard(text: str) -> str:
    """
    Return the first matching decision, checked in this order:
      empty → too_long → blocked_keyword → repeated_chars → allow

    Notes:
    - empty: nothing left after trimming
    - too_long: more than 300 characters *as typed* (before trim for length? brief says
      "more than 300 characters as typed" — use len(text) on the original string)
    - blocked_keyword: lower-cased text contains one of the four phrases
    - repeated_chars: any character repeated 8+ times in a row
    """
    if text.strip() == "":
        return "empty"
    if len(text) > 300:
        return "too_long"
    low = text.lower()
    for phrase in BLOCKED_PHRASES:
        if phrase in low:
            return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """
    Allow at most max_calls in the half-open interval (t - window_seconds, t].

    A denied call is NOT counted toward the window.
    """

    def __init__(self, max_calls: int = 10, window_seconds: int = 60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._allowed_times: list[float] = []

    def allow(self, timestamp: float) -> bool:
        """Return True if the call at `timestamp` is allowed."""
        # Drop timestamps outside (t - window, t]
        lo = timestamp - self.window_seconds
        self._allowed_times = [t for t in self._allowed_times if lo < t <= timestamp]
        if len(self._allowed_times) < self.max_calls:
            self._allowed_times.append(timestamp)
            return True
        return False


def main() -> None:
    os.makedirs("outputs", exist_ok=True)

    # --- Guard tests ---
    tests = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    rows = []
    for _, row in tests.iterrows():
        got = guard(row["text"])
        rows.append({
            "test_id": row["test_id"],
            "expected": row["expected"],
            "got": got,
            "pass": got == row["expected"],
        })
    guard_df = pd.DataFrame(rows)
    guard_df.to_csv("outputs/guard_results.csv", index=False)
    print("guard passes", int(guard_df["pass"].sum()), "/", len(guard_df))

    # --- Rate limiter walk -----
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl_rows = []
    for i, ts in enumerate(timestamps):
        rl_rows.append({
            "index": i,
            "timestamp": ts,
            "allowed": limiter.allow(ts),
        })
    pd.DataFrame(rl_rows).to_csv("outputs/rate_limit_results.csv", index=False)
    print(pd.DataFrame(rl_rows).to_string(index=False))


if __name__ == "__main__":
    main()
