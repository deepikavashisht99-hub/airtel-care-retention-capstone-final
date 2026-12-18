"""
Part E1 — Validated ticket extraction with retry + feedback.

Runs on the first 300 clean tickets (ticket_id order) with clean_for_prompt applied.
Writes extraction_tradeoff.csv, extraction_results.csv (max_attempts=2),
prompt_cleaning.json and extraction_quality.json.

How to run:
    python part_e_extract.py
"""

from __future__ import annotations

import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

# Map ticket category → contract issue_type for quality agreement.
CATEGORY_TO_ISSUE = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id: str, text: str, max_attempts: int) -> dict:
    """
    Call mock_extract up to max_attempts times.

    On parse/check failure, the next prompt includes feedback starting with
    "Your previous response was invalid:" placed BEFORE the MESSAGE: line.
    After max_attempts, the ticket is rejected with its last failure reason.
    """
    feedback = ""
    last_reason = "validation"
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            obj = parse(raw)
        except ValueError:
            last_reason = "parse"
            feedback = "Your previous response was invalid: response was not valid JSON."
            continue
        problems = check(obj)
        if problems:
            last_reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems)
            continue
        # Success
        return {
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": obj.get("issue_type", ""),
            "urgency": obj.get("urgency", ""),
            "prompt_chars": 0,  # filled by caller cumulatively
            "_prompts": [],  # filled below
            "_last_prompt": prompt,
        }
    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "issue_type": "",
        "urgency": "",
        "_last_prompt": build_prompt(text, feedback),
    }


def run_batch(tickets: pd.DataFrame, max_attempts: int) -> tuple[list[dict], int, int]:
    """
    Extract every ticket. Returns (rows, total_model_calls, total_prompt_chars).

    mean_attempts = total_model_calls / 300 (rejected tickets count max_attempts calls).
    """
    rows = []
    total_calls = 0
    total_chars = 0
    for _, row in tickets.iterrows():
        tid = row["ticket_id"]
        text = clean_for_prompt(str(row["text"]))
        # Track prompt chars across all attempts for this ticket
        feedback = ""
        accepted = None
        last_reason = "validation"
        for attempt in range(1, max_attempts + 1):
            prompt = build_prompt(text, feedback)
            total_chars += len(prompt)
            total_calls += 1
            raw = mock_extract(prompt, tid, attempt)
            try:
                obj = parse(raw)
            except ValueError:
                last_reason = "parse"
                feedback = "Your previous response was invalid: response was not valid JSON."
                continue
            problems = check(obj)
            if problems:
                last_reason = "validation"
                feedback = "Your previous response was invalid: " + "; ".join(problems)
                continue
            accepted = {
                "ticket_id": tid,
                "status": "accepted",
                "attempts": attempt,
                "failure_reason": "",
                "issue_type": obj["issue_type"],
                "urgency": obj["urgency"],
                "category": row["category"],
            }
            break
        if accepted is None:
            rows.append({
                "ticket_id": tid,
                "status": "rejected",
                "attempts": max_attempts,
                "failure_reason": last_reason,
                "issue_type": "",
                "urgency": "",
                "category": row["category"],
            })
        else:
            rows.append(accepted)
    return rows, total_calls, total_chars


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    tickets = tickets.sort_values("ticket_id").head(300).reset_index(drop=True)

    # Prompt cleaning stats over the 300 texts
    before = sum(len(t) for t in tickets["text"])
    after = sum(len(clean_for_prompt(t)) for t in tickets["text"])
    reduction_pct = round(100.0 * (before - after) / before, 2)
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(
            {"chars_before": before, "chars_after": after, "reduction_pct": reduction_pct},
            f,
            indent=2,
        )
        f.write("\n")

    tradeoff = []
    results_for_2 = None
    for max_attempts in (1, 2, 3):
        rows, calls, chars = run_batch(tickets, max_attempts)
        accepted = sum(1 for r in rows if r["status"] == "accepted")
        rejected = 300 - accepted
        tradeoff.append({
            "max_attempts": max_attempts,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": round(calls / 300.0, 4),
            "prompt_chars": chars,
        })
        if max_attempts == 2:
            results_for_2 = rows
        print(f"max_attempts={max_attempts}: accepted={accepted} rejected={rejected} "
              f"mean_attempts={calls/300:.4f} prompt_chars={chars}")

    pd.DataFrame(tradeoff).to_csv("outputs/extraction_tradeoff.csv", index=False)

    # Results for max_attempts=2
    out_cols = ["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]
    res_df = pd.DataFrame(results_for_2)[out_cols]
    res_df.to_csv("outputs/extraction_results.csv", index=False)

    # Quality: issue_type agreement on accepted tickets
    accepted_rows = [r for r in results_for_2 if r["status"] == "accepted"]
    agree = 0
    for r in accepted_rows:
        gold = CATEGORY_TO_ISSUE.get(r["category"], "other")
        if r["issue_type"] == gold:
            agree += 1
    agreement = agree / len(accepted_rows) if accepted_rows else 0.0
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(
            {"accepted": len(accepted_rows), "issue_type_agreement": agreement},
            f,
            indent=2,
        )
        f.write("\n")
    print("quality", len(accepted_rows), agreement)


if __name__ == "__main__":
    main()
