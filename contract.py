"""
Part E1 — Single extraction contract used both to write the prompt and to check replies.

The allowed values live in ONE dictionary (CONTRACT). build_prompt serialises it;
check() validates against the same object — no second copy of the lists.
"""

from __future__ import annotations

import json
from typing import Any

# ---------------------------------------------------------------------------
# CONTRACT — single source of truth for prompt + validator
# ---------------------------------------------------------------------------
CONTRACT: dict[str, Any] = {
    "reasoning": {"type": "string", "description": "one sentence"},
    "customer_name": {"type": ["string", "null"]},
    "product": {"type": ["string", "null"]},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": ["number", "null"]},  # a boolean is NOT a number
}


def clean_for_prompt(text: str) -> str:
    """Remove '!' and collapse whitespace — keeps the message readable for the model."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text: str, feedback: str = "") -> str:
    """
    Build the extraction prompt.

    Order matters: instruction → contract JSON → optional feedback → MESSAGE: last.
    The stand-in mock_extract reads everything after the last MESSAGE: as customer text,
    so feedback MUST appear before MESSAGE: or it contaminates extraction.
    """
    parts = [
        "Write only valid JSON following this contract",
        json.dumps(CONTRACT, ensure_ascii=False),
    ]
    if feedback:
        # Feedback line must start with this exact prefix (brief).
        if not feedback.startswith("Your previous response was invalid:"):
            feedback = "Your previous response was invalid: " + feedback
        parts.append(feedback)
    parts.append("MESSAGE: " + text)
    return "\n".join(parts)


def parse(raw: str) -> dict[str, Any]:
    """
    Strict JSON object parse. No repairing — a markdown fence is a parse failure.
    Raises ValueError when the reply is not a JSON object.
    """
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"parse error: {e}") from e
    if not isinstance(obj, dict):
        raise ValueError("parse error: not a JSON object")
    return obj


def _is_number(v: Any) -> bool:
    """True for int/float but NOT bool (bool is a subclass of int in Python)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def check(result: dict[str, Any]) -> list[str]:
    """
    Return a list of human-readable problems (missing keys, wrong types, bad values).
    Uses CONTRACT for allowed lists — no duplicated literals.
    """
    problems: list[str] = []
    for key, rules in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key: {key}")
            continue
        val = result[key]
        allowed_types = rules["type"]
        if not isinstance(allowed_types, list):
            allowed_types = [allowed_types]

        ok_type = False
        for t in allowed_types:
            if t == "string" and isinstance(val, str):
                ok_type = True
            elif t == "null" and val is None:
                ok_type = True
            elif t == "boolean" and isinstance(val, bool):
                ok_type = True
            elif t == "number" and _is_number(val):
                ok_type = True
        if not ok_type:
            problems.append(f"wrong type for {key}: got {type(val).__name__}")
            continue

        if "allowed" in rules and val is not None:
            if val not in rules["allowed"]:
                problems.append(f"value outside allowed for {key}: {val!r}")

    return problems
