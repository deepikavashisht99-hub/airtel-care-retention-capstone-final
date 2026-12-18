"""
Part A — Schema validator used on raw and cleaned subscriber records.

validate_record(record, schema) returns a list of (field, rule) violation pairs.
It never normalises values: "One-Year" is a contract violation, not a fix.

How to run (usually imported by part_a_clean.py):
    from schema_check import SCHEMA, validate_record
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# SCHEMA — committed verbatim from the brief. Used for both raw and clean.
# ---------------------------------------------------------------------------
SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"],
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"],
    },
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def _is_missing(value: Any) -> bool:
    """True when the value is empty / placeholder after string conversion."""
    if value is None:
        return True
    s = str(value).strip()
    return s == "" or s.lower() in {"na", "null", "none"}


def safe_int(value: Any) -> int | None:
    """Convert to int without crashing; return None on failure."""
    try:
        # Reject bools: True/False are subclasses of int in Python.
        if isinstance(value, bool):
            return None
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def safe_float(value: Any) -> float | None:
    """Convert to float without crashing; return None on failure."""
    try:
        if isinstance(value, bool):
            return None
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def validate_record(record: dict[str, Any], schema: dict[str, dict[str, Any]]) -> list[tuple[str, str]]:
    """
    Validate one record against the schema.

    Returns a list of (field, rule) pairs for every broken rule.
    Order of checks per field: required → type → min → max → allowed.
    A missing value breaks only `required` and stops further checks on that field.
    """
    violations: list[tuple[str, str]] = []

    for field, rules in schema.items():
        raw = record.get(field, "")

        # --- required ---
        if rules.get("required") and _is_missing(raw):
            violations.append((field, "required"))
            continue  # stop further checks on this field

        # Skip remaining checks if the value is missing but not required
        # (none of our schema fields are optional, but keep the path safe).
        if _is_missing(raw):
            continue

        expected_type = rules.get("type")

        # --- type ---
        if expected_type == "str":
            # Anything that is not missing is accepted as a string representation.
            typed: Any = str(raw)
        elif expected_type == "int":
            typed = safe_int(raw)
            if typed is None:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            typed = safe_float(raw)
            if typed is None:
                violations.append((field, "type"))
                continue
        else:
            typed = raw

        # --- min / max (numeric only) ---
        if "min" in rules:
            if typed < rules["min"]:
                violations.append((field, "min"))
        if "max" in rules:
            if typed > rules["max"]:
                violations.append((field, "max"))

        # --- allowed (exact membership; no normalisation) ---
        if "allowed" in rules:
            # Compare against the string form for string fields; for others use typed.
            check_val = typed if expected_type != "str" else str(raw)
            # For string allowed lists, compare the raw string as-is (no strip beyond
            # what the caller already did — the brief says the validator must not
            # normalise). Use the value as present in the record.
            if expected_type == "str":
                check_val = str(raw)
            if check_val not in rules["allowed"]:
                violations.append((field, "allowed"))

    return violations
