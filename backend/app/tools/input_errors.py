"""Plain-language messages for invalid tool input.

Pydantic's own messages ("String should have at least 1 character", "Input
should be a valid date or datetime, invalid character in year") are written
for developers. These say which value is wrong and what a right one looks
like, so the assistant can pass them on to the user as they are.
"""

from typing import Any

from pydantic import ValidationError
from pydantic_core import ErrorDetails

from app.services.shipment_sheet import COLUMNS

FIELD_LABELS: dict[str, str] = {spec.field: spec.header for spec in COLUMNS}
FIELD_LABELS.update({
    "recipient_name": "Recipient name",
    "sender_name": "Sender name",
    "delivery_window": "Delivery window",
    "shipment_id": "Shipment number",
    "status": "Status",
    "reason": "Reason",
    "description": "Description",
})

PHONE_FIELDS = {"recipient_phone", "sender_phone"}
EMAIL_FIELDS = {"recipient_email", "sender_email"}

PHONE_HINT = (
    "Give it with the country code, e.g. +56912345678, or as a 9-digit "
    "Chilean mobile such as 9 1234 5678."
)
DATE_HINT = "Try e.g. tomorrow, next Monday, 24/12 or 2026-12-24."

_DATE_ERRORS = {"date_parsing", "date_type", "date_from_datetime_parsing",
                "date_from_datetime_inexact", "datetime_parsing", "datetime_type"}
_INT_ERRORS = {"int_parsing", "int_type", "int_from_float"}
_NUMBER_ERRORS = {"float_parsing", "float_type", "decimal_parsing"}


def field_label(name: str) -> str:
    return FIELD_LABELS.get(name) or name.replace("_", " ").capitalize()


def describe_errors(exc: ValidationError) -> list[dict[str, Any]]:
    """One entry per invalid value: field, label, value given, problem."""
    problems: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for error in exc.errors():
        loc = error.get("loc") or ()
        name = str(loc[0]) if loc else ""
        problem = _problem(name, error)
        if (name, problem) in seen:
            continue
        seen.add((name, problem))
        entry: dict[str, Any] = {"problem": problem}
        if _is_missing(error):
            entry["missing"] = True
        if name:
            entry = {"field": name, "label": field_label(name), **entry}
            given = error.get("input")
            if not _is_missing(error) and isinstance(given, (str, int, float)):
                entry["value"] = given
        problems.append(entry)
    return problems


def validation_summary(exc: ValidationError) -> str:
    """The problems as one line, e.g. for a row of an uploaded file."""
    parts = []
    for p in describe_errors(exc):
        if p.get("missing"):
            parts.append(f"{p['label']} is missing.")
        else:
            parts.append(f"{p['label']}: {p['problem']}" if p.get("label") else p["problem"])
    return " ".join(parts)


def _is_missing(error: ErrorDetails) -> bool:
    """Not given, or given blank (blank text is cleaned to None)."""
    return error.get("type") == "missing" or (
        error.get("input") is None and error.get("type", "").endswith("_type")
    )


def _problem(name: str, error: ErrorDetails) -> str:
    kind = error.get("type", "")
    ctx = error.get("ctx") or {}
    given = error.get("input")
    shown = f"'{given}'" if isinstance(given, (str, int, float)) else "This value"
    custom = str(error.get("msg", "")).removeprefix("Value error, ").strip()

    if _is_missing(error):
        return "This is required; please provide it."
    if name in PHONE_FIELDS and kind == "value_error":
        return f"{shown} is not a valid phone number. {PHONE_HINT}"
    if name in EMAIL_FIELDS and kind == "value_error":
        return f"{shown} is not a valid email address, e.g. name@example.com."
    if name == "pickup_date" and kind == "value_error":
        return "The pick-up date cannot be in the past. " + DATE_HINT
    if kind in _DATE_ERRORS:
        return f"{shown} is not a date I can read. {DATE_HINT}"
    if name == "number_of_packages" and kind in (
        _INT_ERRORS | {"greater_than_equal", "less_than_equal", "greater_than", "less_than"}
    ):
        return f"{shown} is not a valid number of packages; it must be from 1 to 6."
    if name == "custom_weight_kg" and kind in (
        _NUMBER_ERRORS | {"greater_than_equal", "less_than_equal", "greater_than", "less_than"}
    ):
        return f"{shown} is not a valid weight; give the weight in kg, e.g. 2.5 kg."
    if kind == "string_too_short":
        if ctx.get("min_length", 1) <= 1:
            return "This cannot be empty."
        return f"{shown} is too short; it needs at least {ctx['min_length']} characters."
    if kind == "string_too_long":
        return f"This is too long; it can have at most {ctx.get('max_length')} characters."
    if kind in {"greater_than_equal", "greater_than"}:
        limit = ctx.get("ge", ctx.get("gt"))
        return f"{shown} is too small; it must be at least {limit}."
    if kind in {"less_than_equal", "less_than"}:
        limit = ctx.get("le", ctx.get("lt"))
        return f"{shown} is too large; it must be at most {limit}."
    if kind in _INT_ERRORS:
        return f"{shown} is not a whole number."
    if kind in _NUMBER_ERRORS:
        return f"{shown} is not a number."
    if kind in {"bool_parsing", "bool_type"}:
        return f"{shown} is not a yes or no answer."
    if kind in {"literal_error", "enum"}:
        return f"{shown} is not one of the allowed values: {ctx.get('expected')}."
    if kind in {"string_type", "dict_type", "list_type"}:
        return f"{shown} is not the right kind of value."
    if custom:
        return custom[0].upper() + custom[1:] + ("" if custom.endswith(".") else ".")
    return f"{shown} is not valid."
