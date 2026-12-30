"""Write tools: change a shipment's status and create a shipment.

Both follow the web app's own requests:
- status change: the "Update shipment status" dialog
  (`update-shipment-status-dialog.component.ts`), a multipart POST whose
  `payload` part is the dialog's form value as JSON;
- creation: the "Create shipment" page (`shipment.component.ts`), which
  geocodes the address(es) and then POSTs the shipment to `shipment/save`.
  The shipment type decides which fields the page asks for and the shape of
  the request, see `ShipmentTypeRule`:
    Standard  origin shipper  -> address entered (recipient entered)
    Transfer  origin shipper  -> destination shipper (recipient = that shipper)
    Spot      address entered -> address entered (sender and recipient entered)
    Reverse   address entered -> destination shipper (sender entered)
  Shipments read from an uploaded spreadsheet are checked row by row the same
  way and, once confirmed, saved one request per shipment.

Every write takes two steps. `prepare_*` checks and resolves the user's input
against Deliverando, stores the exact request and returns a summary with a
confirmation id; `confirm_shipment_action` sends it once the user has agreed
in a later message (see `app.agent.pending_actions`).
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from difflib import SequenceMatcher
import hashlib
import json
import re
import time
from typing import Any, Literal
import unicodedata

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolRuntime
from pydantic import (
    BaseModel,
    Field,
    ValidationError,
    create_model,
    field_validator,
    model_validator,
)

from app.agent.context import AgentRuntimeContext
from app.agent.display import result_block, review_block
from app.agent.pending_actions import PendingAction
from app.agent.progress import report_progress
from app.agent.suggestions import SuggestedOption, Suggestions
from app.services.deliverando_api import (
    DeliverandoAPIError,
    DeliverandoAPIService,
    DeliverandoNotFoundError,
    DeliverandoRejectedError,
    EndpointName,
)
from app.services.shipment_sheet import COLUMNS
from app.tools.natural_input import (
    parse_bool,
    parse_count,
    parse_date,
    parse_hour,
    parse_phone,
    parse_weight_kg,
    split_full_name,
    split_window,
    weight_in_text,
    weight_range,
)
from app.tools.input_errors import validation_summary
from app.tools.shipment_tools import ShipmentIdInput, _default_list_body

STATUS_UPDATE = "update_shipment_status"
SHIPMENT_CREATE = "create_shipment"
BULK_CREATE = "create_shipments_from_upload"
# Shipments saved in Deliverando at once when creating from a file.
BULK_CONCURRENCY = 4
# Reads at once meanwhile: address checks, and look-ups of the new numbers.
BULK_READ_CONCURRENCY = 8
_MAX_LISTED_PROBLEMS = 30
_MAX_PREVIEW_SHIPMENTS = 10
_MAX_REPORTED_RESULTS = 50

# Status 11 is hidden from every status picker in the web app.
HIDDEN_STATUS_IDS = {11}
FAILED_STATUS_ID = 7
# How the names of statuses that can carry a reason start, in both languages.
_REASON_WORDS = ("fail", "fall", "cancel", "anul")
CUSTOM_PACKAGE_TYPE_ID = 5
CUSTOM_PACKAGE_LABEL = "Custom"
# The web page's "Total Shipment Weight" picker (shipment.component.ts
# weightList): each option's value is the packageType id sent to the API,
# so the options shown in chat are these, not the shipment-types names.
PACKAGE_WEIGHT_BANDS: tuple[tuple[int, str, float, float], ...] = (
    (4, "Between 0 and 4 kg", 0.0, 4.0),
    (9, "Between 4 and 9 kg", 4.0, 9.0),
    (15, "Between 9 and 15 kg", 9.0, 15.0),
    (20, "Between 15 and 20 kg", 15.0, 20.0),
)
PACKAGE_OPTION_LABELS: dict[int, str] = {
    **{band_id: label for band_id, label, _, _ in PACKAGE_WEIGHT_BANDS},
    CUSTOM_PACKAGE_TYPE_ID: CUSTOM_PACKAGE_LABEL,
}
GEOCODE_OK = "OK"
GEOCODE_PARTIAL = "PARTIALLY_NORMALIZED"
DELIVERY_START_TIMES = tuple(f"{hour}:00" for hour in range(10, 17))
DELIVERY_END_TIMES = tuple(f"{hour}:00" for hour in range(15, 22))



@dataclass(frozen=True)
class ShipmentTypeRule:
    """What the web app's create page asks for with each shipment type."""

    name: str
    default_id: int
    """The web app's `SHIPMENT_TYPE_IDS`, used when no type endpoint is configured."""
    codes: tuple[str, ...]
    """Codes Deliverando may return for the type (DELIVERY is the old Standard)."""
    origin_shipper: bool
    """Origin is a shipper picked from the list (`shipper`)."""
    destination_shipper: bool
    """Destination is a shipper picked from the list (`destination_shipper`)."""
    delivery_window: bool


STANDARD, TRANSFER, SPOT, REVERSE = "STANDARD", "TRANSFER", "SPOT", "REVERSE"
SHIPMENT_TYPE_RULES: dict[str, ShipmentTypeRule] = {
    STANDARD: ShipmentTypeRule("Standard", 1, (STANDARD, "DELIVERY"), True, False, True),
    TRANSFER: ShipmentTypeRule("Transfer", 2, (TRANSFER,), True, True, False),
    SPOT: ShipmentTypeRule("Spot", 3, (SPOT,), False, False, False),
    REVERSE: ShipmentTypeRule("Reverse", 4, (REVERSE,), False, True, False),
}
_SHIPMENT_TYPE_ALIASES = {
    STANDARD: ("standard", "estandar", "delivery", "entrega", "normal", "regular",
               "home delivery", "despacho", "despacho a domicilio", "1"),
    TRANSFER: ("transfer", "transferencia", "traspaso", "traslado", "store transfer",
               "between stores", "entre tiendas", "transfer between stores", "2"),
    SPOT: ("spot", "puntual", "point to point", "punto a punto", "address to address",
           "3"),
    REVERSE: ("reverse", "reversa", "inversa", "inverso", "devolucion", "retiro",
              "logistica inversa", "return", "returns", "return to store", "pickup",
              "pick up", "devolver", "4"),
}
# Words around a type name that say nothing about which type it is.
_TYPE_FILLER = {"shipment", "shipments", "envio", "envios", "type", "tipo", "de",
                "the", "a", "an", "un", "una", "service", "servicio", "order"}
# Fields the user enters for each end that is not a shipper from the list.
_RECIPIENT_FIELDS = (
    "recipient_first_name", "recipient_last_name", "recipient_phone",
    "state", "zone", "address",
)
_SENDER_FIELDS = (
    "sender_first_name", "sender_last_name", "sender_phone",
    "origin_state", "origin_zone", "origin_address",
)
MAX_PACKAGES_PARAM = "MAX_NUMBER_OF_PACKAGES"
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_PHONE = re.compile(r"^\+\d{8,15}$")
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_MAX_LISTED_OPTIONS = 40

NEXT_STEP = (
    "Nothing has been changed yet. Show this summary to the user and ask them "
    "to confirm. Call confirm_shipment_action with this confirmation_id only "
    "after the user explicitly agrees in their next message."
)


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #


# Lists the status change looks values up in. They rarely change, and
# re-reading them on every change made it slow, so they are kept a while,
# separately for each access token (a user may only see some of them).
CACHED_CATALOGS = frozenset(
    {
        EndpointName.UPDATE_STATUS_OPTIONS,
        EndpointName.CANCEL_CODES,
        EndpointName.FAILED_CODES,
    }
)
CATALOG_TTL_SECONDS = 10 * 60
_MAX_CACHED_CATALOGS = 500


class _CatalogCache:
    """In-memory lists per (endpoint, token), with expiry and a size cap."""

    def __init__(self, ttl_seconds: float = CATALOG_TTL_SECONDS) -> None:
        self._ttl = ttl_seconds
        self._entries: dict[tuple[EndpointName, str], tuple[float, list[dict[str, Any]]]] = {}

    @staticmethod
    def _key(endpoint: EndpointName, token: str) -> tuple[EndpointName, str]:
        # Never keep the token itself.
        return endpoint, hashlib.sha256(token.encode("utf-8")).hexdigest()

    def get(self, endpoint: EndpointName, token: str) -> list[dict[str, Any]] | None:
        entry = self._entries.get(self._key(endpoint, token))
        if entry is None or time.monotonic() - entry[0] > self._ttl:
            return None
        return entry[1]

    def put(self, endpoint: EndpointName, token: str, items: list[dict[str, Any]]) -> None:
        now = time.monotonic()
        for key in [k for k, (at, _) in self._entries.items() if now - at > self._ttl]:
            del self._entries[key]
        while len(self._entries) >= _MAX_CACHED_CATALOGS:
            del self._entries[next(iter(self._entries))]  # oldest first
        self._entries[self._key(endpoint, token)] = (now, items)


def shipment_type_code(value: Any) -> str:
    """Normalise to the type's code: STANDARD, TRANSFER, SPOT or REVERSE."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return STANDARD
    folded = re.sub(r"[^a-z0-9]+", " ", _fold(str(value))).strip()
    # Only around the name: "a" inside "punto a punto" is part of it.
    words = folded.split()
    while words and words[0] in _TYPE_FILLER:
        words.pop(0)
    while words and words[-1] in _TYPE_FILLER:
        words.pop()
    essential = " ".join(words)
    for candidate in (folded, essential):
        for code, aliases in _SHIPMENT_TYPE_ALIASES.items():
            if candidate in aliases or candidate == code.lower():
                return code
    raise ValueError(
        f"'{value}' is not a shipment type; use Standard, Transfer, Spot or Reverse"
    )


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value or None


class StatusUpdateInput(ShipmentIdInput):
    status: str = Field(
        min_length=1,
        max_length=100,
        description="New status: its name (English or Spanish), code, or id.",
    )
    reason: str | None = Field(
        default=None,
        max_length=200,
        description=(
            "Optional reason code or its description, only for a failed "
            "delivery (failed-delivery code) or a cancellation (cancellation "
            "code). Leave empty for other statuses; put free text in "
            "description. Text that matches no code is kept as the description."
        ),
    )
    description: str | None = Field(
        default=None, max_length=500, description="Free-text note for the change."
    )
    delivered_person: str | None = Field(
        default=None, max_length=100, description="Who received the shipment."
    )
    driver_name: str | None = Field(default=None, max_length=100)
    transport_provider_name: str | None = Field(default=None, max_length=100)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    update_time: datetime | None = Field(
        default=None, description="When the change happened; defaults to now."
    )

    @field_validator(
        "reason", "description", "delivered_person", "driver_name",
        "transport_provider_name",
    )
    @classmethod
    def strip_text(cls, value: str | None) -> str | None:
        return _clean(value)


_FIELD_LABELS = {spec.field: spec.header for spec in COLUMNS}


class CreateShipmentInput(BaseModel):
    shipment_type: str = Field(
        default="Standard", max_length=40, validate_default=True,
        description=(
            "Standard (default: from a shipper to an address), Transfer (from a "
            "shipper to another shipper), Spot (from an address to an address) or "
            "Reverse (from an address back to a shipper). English or Spanish."
        ),
    )
    shipper: str | None = Field(
        default=None, min_length=1, max_length=150,
        description=(
            "Origin shipper (name, company short name or id). Standard and "
            "Transfer only."
        ),
    )
    destination_shipper: str | None = Field(
        default=None, min_length=1, max_length=150,
        description=(
            "Shipper receiving the shipment (name, company short name or id). "
            "Transfer and Reverse only; its address and contact are used as "
            "the destination and recipient."
        ),
    )
    customer_order: str = Field(
        min_length=1, max_length=100, description="Customer order number."
    )
    sender_first_name: str | None = Field(
        default=None, max_length=100, description="Spot and Reverse: sender at the origin."
    )
    sender_last_name: str | None = Field(default=None, max_length=100)
    sender_name: str | None = Field(
        default=None, max_length=200,
        description="Sender's full name, when not split into first and last name.",
    )
    sender_phone: str | None = Field(
        default=None, max_length=25,
        description=(
            "Sender phone as the user wrote it, e.g. +56912345678 or 9 1234 5678."
        ),
    )
    sender_email: str | None = Field(default=None, max_length=320)
    sender_company: str | None = Field(default=None, max_length=150)
    origin_state: str | None = Field(
        default=None, max_length=100, description="Spot and Reverse: pick-up region."
    )
    origin_zone: str | None = Field(
        default=None, max_length=100, description="Spot and Reverse: pick-up comuna."
    )
    origin_address: str | None = Field(
        default=None, max_length=300, description="Spot and Reverse: pick-up street and number."
    )
    origin_address_line_2: str | None = Field(default=None, max_length=200)
    origin_city: str | None = Field(default=None, max_length=100)
    origin_zip_code: str | None = Field(default=None, max_length=20)
    origin_instructions: str | None = Field(
        default=None, max_length=500, description="Pick-up instructions."
    )
    recipient_first_name: str | None = Field(
        default=None, max_length=100, description="Standard and Spot."
    )
    recipient_last_name: str | None = Field(default=None, max_length=100)
    recipient_name: str | None = Field(
        default=None, max_length=200,
        description="Recipient's full name, when not split into first and last name.",
    )
    recipient_phone: str | None = Field(
        default=None, max_length=25,
        description=(
            "Recipient phone as the user wrote it, e.g. +56912345678 or 9 1234 5678."
        ),
    )
    recipient_email: str | None = Field(default=None, max_length=320)
    recipient_company: str | None = Field(default=None, max_length=150)
    state: str | None = Field(
        default=None, max_length=100, description="Standard and Spot: destination region."
    )
    zone: str | None = Field(
        default=None, max_length=100,
        description="Standard and Spot: destination zone (comuna).",
    )
    address: str | None = Field(
        default=None, max_length=300,
        description="Standard and Spot: destination street and number.",
    )
    address_line_2: str | None = Field(
        default=None, max_length=200, description="Apartment, floor, etc."
    )
    city: str | None = Field(default=None, max_length=100)
    zip_code: str | None = Field(default=None, max_length=20)
    package_type: str = Field(
        min_length=1, max_length=100,
        description=(
            "Total shipment weight, as on the web page: 'Between 0 and 4 kg', "
            "'Between 4 and 9 kg', 'Between 9 and 15 kg', 'Between 15 and "
            "20 kg' or 'Custom' (then custom_weight_kg), or a weight such as "
            "'3 kg'."
        ),
    )
    number_of_packages: int = Field(
        default=1, ge=1, le=6, description="1 to 6; words like 'two boxes' also work."
    )
    custom_weight_kg: float | None = Field(
        default=None, ge=1, le=10000,
        description="Weight in kg (e.g. '2,5 kg'); required only for the Custom package type.",
    )
    pickup_date: date = Field(
        description=(
            "Pick-up date, today or later. Pass the user's words when they used "
            "a relative or written date ('tomorrow', 'next Monday', 'mañana', "
            "'24/12', '24 de diciembre'); it is converted here."
        ),
    )
    delivery_window: str | None = Field(
        default=None, max_length=60,
        description=(
            "Standard only. The window as the user wrote it, e.g. '10-15', "
            "'10am to 3pm', 'entre 10 y 15'; instead of the start and end times."
        ),
    )
    delivery_start_time: str | None = Field(
        default=None,
        description="Standard only. Window start: a whole hour from 10:00 to 16:00 (10am works).",
    )
    delivery_end_time: str | None = Field(
        default=None,
        description="Standard only. Window end: a whole hour from 15:00 to 21:00 (3pm works).",
    )
    customer_ref1: str | None = Field(default=None, max_length=100)
    customer_ref2: str | None = Field(default=None, max_length=100)
    delivery_instructions: str | None = Field(default=None, max_length=500)
    notify_by_email: bool = False
    notify_by_phone: bool = False

    @model_validator(mode="before")
    @classmethod
    def split_free_text(cls, data: Any) -> Any:
        """Full names and a written window, split into the fields the form has."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for prefix in ("recipient", "sender"):
            first_key, last_key = f"{prefix}_first_name", f"{prefix}_last_name"
            full = _clean(data.get(f"{prefix}_name")) if isinstance(
                data.get(f"{prefix}_name"), str) else None
            first = _clean(data.get(first_key)) if isinstance(
                data.get(first_key), str) else data.get(first_key)
            if full and not first:
                data[first_key], last = split_full_name(full)
                if last and not data.get(last_key):
                    data[last_key] = last
            elif isinstance(first, str) and " " in first and not data.get(last_key):
                # "Juan Pérez" given as the first name alone.
                data[first_key], data[last_key] = split_full_name(first)
        window = split_window(data.get("delivery_window"))
        if window and not data.get("delivery_start_time"):
            data["delivery_start_time"] = window[0]
            if window[1] and not data.get("delivery_end_time"):
                data["delivery_end_time"] = window[1]
        return data

    @field_validator(
        "shipper", "destination_shipper", "customer_order", "sender_first_name",
        "sender_last_name", "sender_email", "sender_company", "origin_state",
        "origin_zone", "origin_address", "origin_address_line_2", "origin_city",
        "origin_zip_code", "origin_instructions", "recipient_first_name",
        "recipient_last_name", "recipient_email", "recipient_company", "state",
        "zone", "address", "address_line_2", "city", "zip_code", "package_type",
        "customer_ref1", "customer_ref2", "delivery_instructions",
        "delivery_start_time", "delivery_end_time", "recipient_name", "sender_name",
        "delivery_window", mode="before",
    )
    @classmethod
    def strip_text(cls, value: Any) -> Any:
        return _clean(value) if isinstance(value, str) else value

    @field_validator("pickup_date", mode="before")
    @classmethod
    def read_date(cls, value: Any) -> Any:
        return parse_date(value)

    @field_validator("number_of_packages", mode="before")
    @classmethod
    def read_count(cls, value: Any) -> Any:
        return parse_count(value)

    @field_validator("custom_weight_kg", mode="before")
    @classmethod
    def read_weight(cls, value: Any) -> Any:
        return parse_weight_kg(value)

    @field_validator("notify_by_email", "notify_by_phone", mode="before")
    @classmethod
    def read_yes_no(cls, value: Any) -> Any:
        return parse_bool(value)

    @field_validator("shipment_type", mode="before")
    @classmethod
    def known_type(cls, value: Any) -> str:
        return shipment_type_code(value)

    @field_validator("recipient_phone", "sender_phone", mode="before")
    @classmethod
    def check_phone(cls, value: Any) -> str | None:
        if value is None:
            return None
        value = parse_phone(value)
        if not value:
            return None
        if not _PHONE.match(value):
            raise ValueError("phone numbers must look like +56912345678")
        return value

    @field_validator("recipient_email", "sender_email")
    @classmethod
    def check_email(cls, value: str | None) -> str | None:
        if value is not None and not _EMAIL.match(value):
            raise ValueError(f"'{value}' is not a valid email address")
        return value

    @field_validator("pickup_date")
    @classmethod
    def not_in_past(cls, value: date) -> date:
        if value < date.today():
            raise ValueError("pickup_date cannot be in the past")
        return value

    @property
    def rule(self) -> ShipmentTypeRule:
        return SHIPMENT_TYPE_RULES[self.shipment_type]

    @model_validator(mode="after")
    def check_type_fields(self) -> "CreateShipmentInput":
        """The fields the web form requires for this shipment type."""
        rule = self.rule
        required: list[str] = []
        if rule.origin_shipper:
            required.append("shipper")
        else:
            required.extend(_SENDER_FIELDS)
        if rule.destination_shipper:
            required.append("destination_shipper")
        else:
            required.extend(_RECIPIENT_FIELDS)
        missing = [name for name in required if getattr(self, name) is None]
        if missing:
            raise ValueError(
                f"A {rule.name} shipment needs: "
                + ", ".join(_FIELD_LABELS.get(name, name) for name in missing)
            )
        if (self.address is not None and len(self.address) < 3) or (
            self.origin_address is not None and len(self.origin_address) < 3
        ):
            raise ValueError("addresses need a street and number")
        return self

    @model_validator(mode="after")
    def check_window(self) -> "CreateShipmentInput":
        start, end = self.delivery_start_time, self.delivery_end_time
        if (start or end) and not self.rule.delivery_window:
            raise ValueError(
                f"a delivery window can only be set for Standard shipments, "
                f"not {self.rule.name}"
            )
        if start is not None:
            start = _hour(start)
            if start not in DELIVERY_START_TIMES:
                raise ValueError(
                    "delivery_start_time must be one of " + ", ".join(DELIVERY_START_TIMES)
                )
            # The web form fills in 21:00 when only a start time is picked.
            end = _hour(end) if end else "21:00"
        if end is not None:
            end = _hour(end)
            if end not in DELIVERY_END_TIMES:
                raise ValueError(
                    "delivery_end_time must be one of " + ", ".join(DELIVERY_END_TIMES)
                )
            if start is None:
                raise ValueError("delivery_end_time needs a delivery_start_time")
            if int(end.split(":")[0]) < int(start.split(":")[0]) + 5:
                raise ValueError("the delivery window must be at least 5 hours")
        if (
            self.notify_by_email
            and not self.rule.destination_shipper
            and not self.recipient_email
        ):
            raise ValueError("notify_by_email needs recipient_email")
        self.delivery_start_time, self.delivery_end_time = start, end
        return self


def _all_optional(model: type[BaseModel], name: str) -> type[BaseModel]:
    """The model's fields, all optional and unchecked: values to merge into rows.

    The merged row is validated afterwards as a whole `CreateShipmentInput`.
    """
    # Text is accepted for every field, so "tomorrow" or "two" given for all
    # rows reaches the full model, which reads it.
    fields: dict[str, Any] = {
        key: (info.annotation | str | None,
              Field(default=None, description=info.description))
        for key, info in model.model_fields.items()
    }
    return create_model(name, **fields)


ShipmentFieldValues = _all_optional(CreateShipmentInput, "ShipmentFieldValues")


class UploadedShipmentsInput(BaseModel):
    fill_missing: ShipmentFieldValues | None = Field(
        default=None,
        description=(
            "Values the user gave for cells that are empty in the file, applied "
            "to every row where that cell is empty (e.g. one shipper or pick-up "
            "date for all rows, or the phone missing from a one-row file)."
        ),
    )
    override: ShipmentFieldValues | None = Field(
        default=None,
        description=(
            "Values that replace the file's values on every row. Only for "
            "changes the user explicitly asked for."
        ),
    )


OptionField = Literal[
    "shipment_type", "shipper", "destination_shipper", "state", "zone",
    "origin_state", "origin_zone", "package_type", "number_of_packages",
    "delivery_start_time", "delivery_end_time", "status", "failed_reason",
    "cancel_reason",
]


class FieldOptionsInput(BaseModel):
    field: OptionField = Field(
        description="The value you are about to ask the user for."
    )
    state: str | None = Field(
        default=None, max_length=100,
        description="For zone / origin_zone: the region the user gave (required).",
    )
    shipment_type: str | None = Field(
        default=None, max_length=40,
        description="For shipper / destination_shipper: the shipment type, if known.",
    )
    query: str | None = Field(
        default=None, max_length=100,
        description="Only options containing this text (what the user wrote so far).",
    )


class ConfirmActionInput(BaseModel):
    confirmation_id: str = Field(
        min_length=4, max_length=16,
        description="The confirmation_id returned by a prepare_* tool.",
    )


def _hour(value: str) -> str:
    """Normalise '10', '10:00', '10.00', '10am' or '3 pm' to the web app's 'H:00'."""
    return parse_hour(value)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _fail(message: str, **extra: Any) -> dict[str, Any]:
    return {"ok": False, "error": message, **extra}


def _gmt_now() -> str:
    """The web app's `convertToGMTTime`: UTC as 'DD MMM YYYY hh:mm:ss A'."""
    now = datetime.now(timezone.utc)
    return (
        f"{now.day:02d} {_MONTHS[now.month - 1]} {now.year} "
        f"{now.strftime('%I:%M:%S %p')}"
    )


def _calendar_date(value: date) -> str:
    """PrimeNG 'dd M yy' as used by the pick-up date field, e.g. '05 Dec 2026'."""
    return f"{value.day:02d} {_MONTHS[value.month - 1]} {value.year}"


def _fold(text: str) -> str:
    """Case- and accent-insensitive form, so "penalolen" matches "Peñalolén"."""
    decomposed = unicodedata.normalize("NFKD", text.strip().casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


# A misspelt name is taken when it is this close to one option (0..1) and
# clearly closer to it than to any other; the summary shows what was matched.
_FUZZY_CUTOFF = 0.84
_FUZZY_MARGIN = 0.08
# Shorter names are too common inside other words to be found in free text.
_MIN_CONTAINED_LENGTH = 4
# Private key of a failure dict: the options to offer as buttons. The tool
# wrapper removes it before the model sees the result.
SUGGEST_KEY = "_suggest"


def _plain(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", _fold(text)))


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def _match(
    options: list[dict[str, Any]], wanted: str, keys: tuple[str, ...]
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Find the option the user meant, however they wrote it.

    In order: an exact (case- and accent-insensitive) match on any key; a
    unique option containing what was written; a unique option whose name
    appears in what was written ("Región Metropolitana", "comuna de
    Providencia"); a single near spelling ("Providenca"). Returns the match,
    or None plus the candidates when several fit equally.
    """
    target = _fold(wanted)

    def values(option: dict[str, Any]) -> list[str]:
        return [_fold(str(option[k])) for k in keys if option.get(k) is not None]

    exact = [o for o in options if target in values(o)]
    if len(exact) == 1:
        return exact[0], []
    if len(exact) > 1:
        return None, exact
    partial = [o for o in options if any(target in v for v in values(o))]
    if len(partial) == 1:
        return partial[0], []
    if partial:
        return None, partial
    contained = _named_in(options, wanted, keys)
    if contained is not None:
        return contained, []
    return _closest(options, target, values), []


def _named_in(
    options: list[dict[str, Any]], wanted: str, keys: tuple[str, ...]
) -> dict[str, Any] | None:
    """The option whose name appears, as whole words, in the text; the longest wins."""
    padded = f" {_plain(wanted)} "
    found: list[tuple[int, dict[str, Any]]] = []
    for option in options:
        names = [_plain(str(option[k])) for k in keys if option.get(k) is not None]
        hits = [len(n) for n in names
                if len(n) >= _MIN_CONTAINED_LENGTH and f" {n} " in padded]
        if hits:
            found.append((max(hits), option))
    if not found:
        return None
    found.sort(key=lambda item: item[0], reverse=True)
    if len(found) > 1 and found[0][0] == found[1][0]:
        return None
    return found[0][1]


def _closest(
    options: list[dict[str, Any]], target: str, values: Any
) -> dict[str, Any] | None:
    scored = sorted(
        ((max((_similarity(target, v) for v in values(o)), default=0.0), i)
         for i, o in enumerate(options)),
        reverse=True,
    )
    if not scored or scored[0][0] < _FUZZY_CUTOFF:
        return None
    if len(scored) > 1 and scored[1][0] > scored[0][0] - _FUZZY_MARGIN:
        return None
    return options[scored[0][1]]


def _labels(options: list[dict[str, Any]], key: str) -> list[str]:
    labels = [str(o[key]) for o in options if o.get(key) not in (None, "")]
    return labels[:_MAX_LISTED_OPTIONS]


def _option_label(field_name: str, value: str) -> str:
    """Shipper labels are "SHORT|Name"; buttons show "Name (SHORT)"."""
    if field_name in {"shipper", "destination_shipper"} and "|" in value:
        short, _, name = value.partition("|")
        if short and name and short != "None":
            return f"{name} ({short})"
        return name or short
    return value


def _suggest(
    field_name: str, values: list[str], wanted: str | None = None
) -> Suggestions:
    """Options for a button list; with `wanted`, the closest spellings first."""
    unique = list(dict.fromkeys(v for v in values if v))
    if wanted:
        target = _fold(wanted)
        unique.sort(key=lambda v: _similarity(target, _fold(v)), reverse=True)
    return Suggestions(
        field_name,
        tuple(SuggestedOption(value=_option_label(field_name, v),
                              label=_option_label(field_name, v)) for v in unique),
    )


def _values(options: list[dict[str, Any]], key: str) -> list[str]:
    return [str(o[key]) for o in options if o.get(key) not in (None, "")]


def _not_resolved(
    what: str, wanted: str, candidates: list[dict[str, Any]],
    options: list[dict[str, Any]], key: str, field_name: str,
) -> dict[str, Any]:
    if candidates:
        return _fail(
            f"'{wanted}' matches more than one {what}; ask the user which one.",
            candidates=_labels(candidates, key),
            **{SUGGEST_KEY: _suggest(field_name, _values(candidates, key))},
        )
    return _fail(
        f"Unknown {what} '{wanted}'.",
        available=_labels(options, key),
        **{SUGGEST_KEY: _suggest(field_name, _values(options, key), wanted)},
    )


def _validation_message(exc: ValidationError) -> str:
    """One readable line, naming columns as the template does."""
    return validation_summary(exc)


def _row_problem(row: int, failure: dict[str, Any]) -> dict[str, Any]:
    problem: dict[str, Any] = {"row": row, "error": failure.get("error")}
    options = failure.get("candidates") or failure.get("available")
    if options:
        problem["options"] = options[:10]
    return problem


@dataclass(frozen=True)
class _ResolvedShipment:
    payload: dict[str, Any]
    geocode_destination: bool
    """Standard and Spot: geocode the entered address before saving.

    Transfer and Reverse deliver to a shipper whose address is already geocoded.
    The origin is geocoded whenever the request has an `originSender`.
    """
    summary: dict[str, Any]
    brief: dict[str, Any]
    """A one-line version of the summary, for lists of many shipments."""

    def pending(self) -> dict[str, Any]:
        """What is stored until the user confirms, and later sent."""
        return {"payload": self.payload, "geocodeDestination": self.geocode_destination}


@dataclass
class _CreationLookups:
    """Deliverando's option lists, fetched once and shared by every row of a file."""

    tools: "ShipmentActionTools"
    token: str
    states: list[dict[str, Any]] = field(default_factory=list)
    package_types: list[dict[str, Any]] = field(default_factory=list)
    shipment_types: list[dict[str, Any]] = field(default_factory=list)
    """Enabled types as {"id", "code", "name"}."""
    _shippers: dict[Any, list[dict[str, Any]]] = field(default_factory=dict)
    _zones: dict[Any, list[dict[str, Any]]] = field(default_factory=dict)
    _packages: dict[Any, dict[str, Any]] = field(default_factory=dict)
    _max_packages: dict[Any, int | None] = field(default_factory=dict)

    @property
    def _settings(self) -> Any:
        return self.tools._api.settings

    async def load(self) -> None:
        self.states = await self.tools._list(EndpointName.STATES, self.token)
        self.package_types = await self.tools._list(EndpointName.PACKAGE_TYPES, self.token)
        self.shipment_types = await self._load_shipment_types()

    async def _load_shipment_types(self) -> list[dict[str, Any]]:
        if self._settings.shipment_types_path is None:
            return [
                {"id": rule.default_id, "code": code, "name": rule.name}
                for code, rule in SHIPMENT_TYPE_RULES.items()
            ]
        # The web app's `shipment/enabled-shipment-types`:
        # [{"shipmentTypeId", "code", "name", "option", "enabled"}, ...]
        types = []
        for item in await self.tools._list(EndpointName.SHIPMENT_TYPES, self.token):
            if item.get("enabled") is False:
                continue
            type_id = item.get("shipmentTypeId", item.get("id"))
            name = item.get("name")
            code = str(item.get("code") or name or "").strip().upper()
            if type_id is not None and code:
                types.append({"id": type_id, "code": code, "name": name or code.title()})
        return types

    def shipment_type(self, code: str) -> dict[str, Any] | None:
        codes = SHIPMENT_TYPE_RULES[code].codes
        return next((t for t in self.shipment_types if t["code"] in codes), None)

    async def shippers(self, type_id: Any) -> list[dict[str, Any]]:
        """Shippers that may be used with the type, as the web page lists them."""
        by_type = self._settings.shippers_by_type_path is not None
        key = type_id if by_type else None
        if key not in self._shippers:
            if by_type:
                shippers = await self.tools._list(
                    EndpointName.SHIPPERS_BY_TYPE, self.token, {"shipmentTypeId": type_id}
                )
            else:
                shippers = await self.tools._list(EndpointName.SHIPPERS, self.token)
            for shipper in shippers:
                shipper["label"] = f"{shipper.get('companyShortName')}|{shipper.get('name')}"
                # As the option buttons show it, so a picked button matches exactly.
                shipper["display"] = _option_label("shipper", shipper["label"])
            self._shippers[key] = shippers
        return self._shippers[key]

    async def zones(self, state_id: Any) -> list[dict[str, Any]]:
        if state_id not in self._zones:
            self._zones[state_id] = await self.tools._list(
                EndpointName.ZONES, self.token, {"stateId": state_id}
            )
        return self._zones[state_id]

    async def package_details(self, package_id: Any) -> dict[str, Any]:
        if package_id not in self._packages:
            data = (
                await self.tools._api.get(
                    EndpointName.PACKAGE_TYPE, self.token, {"id": package_id}
                )
            ).data
            self._packages[package_id] = data if isinstance(data, dict) else {}
        return self._packages[package_id]

    async def max_packages(self, shipper_id: Any) -> int | None:
        """The shipper's MAX_NUMBER_OF_PACKAGES operational parameter, if any."""
        if self._settings.operational_params_path is None or shipper_id is None:
            return None
        if shipper_id not in self._max_packages:
            params = await self.tools._list(
                EndpointName.OPERATIONAL_PARAMS, self.token, {"shipperId": shipper_id}
            )
            value = next(
                (p.get("paramValue") for p in params
                 if p.get("paramName") == MAX_PACKAGES_PARAM),
                None,
            )
            try:
                self._max_packages[shipper_id] = int(value) if value is not None else None
            except (TypeError, ValueError):
                self._max_packages[shipper_id] = None
        return self._max_packages[shipper_id]


def _pick_shipper(
    shippers: list[dict[str, Any]], wanted: str, what: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The shipper the user named, or a `_fail` saying why it did not match."""
    if wanted.isdigit():
        shipper = next((s for s in shippers if str(s.get("id")) == wanted), None)
        candidates: list[dict[str, Any]] = []
    else:
        shipper, candidates = _match(
            shippers, wanted, ("name", "companyShortName", "label", "display")
        )
    if shipper is None:
        return None, _not_resolved(
            what, wanted, candidates, shippers, "label", what.replace(" ", "_")
        )
    return shipper, None


def _package_for_weight(
    package_types: list[dict[str, Any]], wanted: str
) -> dict[str, Any] | None:
    """For "3 kg": the one package type whose name covers that weight ("0-4 kg")."""
    weight = weight_in_text(wanted)
    if weight is None:
        return None
    fitting = []
    for package in package_types:
        band = weight_range(str(package.get("shipmentType") or ""))
        if band is not None and band[0] <= weight <= band[1]:
            fitting.append(package)
    return fitting[0] if len(fitting) == 1 else None


def _package_option(wanted: str) -> tuple[int, float | None] | None:
    """The web page's weight option for what the user said, as (id, custom kg).

    Takes an option label ("Between 4 and 9 kg"), its id ("9"), "custom", or
    a weight ("7 kg"); a weight over the last band becomes Custom with it.
    """
    folded = _fold(wanted)
    for band_id, label in PACKAGE_OPTION_LABELS.items():
        if folded in {_fold(label), str(band_id)}:
            return band_id, None
    if folded in {"personalizar", "personalizado"}:
        return CUSTOM_PACKAGE_TYPE_ID, None
    weight = weight_in_text(wanted)
    if weight is None or weight <= 0:
        return None
    for band_id, _, low, high in PACKAGE_WEIGHT_BANDS:
        if low < weight <= high:
            return band_id, None
    return CUSTOM_PACKAGE_TYPE_ID, weight


def _first_set(source: dict[str, Any], *keys: str) -> Any:
    return next((source[k] for k in keys if source.get(k) is not None), None)


def _one_line(*parts: Any) -> str:
    return ", ".join(str(p) for p in parts if p not in (None, ""))


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #


class ShipmentActionTools:
    def __init__(self, api: DeliverandoAPIService) -> None:
        self._api = api
        self._catalogs = _CatalogCache()

    async def _catalog(
        self, endpoint: EndpointName, token: str
    ) -> list[dict[str, Any]]:
        """A list from `CACHED_CATALOGS`, from memory when read recently."""
        cached = self._catalogs.get(endpoint, token)
        if cached is not None:
            return cached
        items = await self._list(endpoint, token)
        if items:  # an empty list may be a hiccup: ask again next time
            self._catalogs.put(endpoint, token, items)
        return items

    async def _prefetch(self, endpoint: EndpointName, token: str) -> None:
        """Load a list into the cache if possible; a failure shows when it is needed."""
        try:
            await self._catalog(endpoint, token)
        except DeliverandoAPIError:
            pass

    async def _list(
        self, endpoint: EndpointName, token: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        result = await self._api.get(endpoint, token, params)
        data = result.data if isinstance(result.data, list) else []
        return [item for item in data if isinstance(item, dict)]

    def _store(
        self, kind: str, payload: dict[str, Any], summary: dict[str, Any],
        context: AgentRuntimeContext,
    ) -> dict[str, Any]:
        confirmation_id = context.pending_actions.add(
            PendingAction(
                kind=kind,
                payload=payload,
                summary=summary,
                thread_id=context.thread_id,
                turn_id=context.turn_id,
            )
        )
        context.display.add(context.thread_id, context.turn_id, review_block(kind, summary))
        return {
            "ok": True,
            "confirmation_id": confirmation_id,
            "action": kind,
            "summary": summary,
            "next_step": NEXT_STEP,
        }

    # -- status change ------------------------------------------------------ #

    async def plain_status(self, wanted: str, token: str) -> dict[str, Any] | None:
        """The one status `wanted` names, and says nothing else besides.

        Stricter than `_match`, which finds a name inside a longer text: here
        extra words ("delivered to the neighbour") mean no match. For a failure
        or cancellation the caller asks the reason, see `reason_field`.
        """
        text = _plain(wanted)
        if not text or text.isdigit():
            return None
        statuses = await self._catalog(EndpointName.UPDATE_STATUS_OPTIONS, token)
        named = [
            (status, [_plain(str(status[k])) for k in ("enUS", "esCL", "code")
                      if status.get(k) is not None])
            for status in statuses
            if status.get("id") is not None and status["id"] not in HIDDEN_STATUS_IDS
        ]
        found = [item for item in named if text in item[1]] or [
            item for item in named if any(f" {text} " in f" {n} " for n in item[1])
        ]
        if len(found) != 1:
            return None
        return found[0][0]

    @staticmethod
    def reason_field(status: dict[str, Any]) -> str | None:
        """The list its reason is picked from, if the status can carry one."""
        if status["id"] == FAILED_STATUS_ID:
            return "failed_reason"
        names = _plain(f"{status.get('enUS') or ''} {status.get('esCL') or ''}")
        if any(word.startswith(_REASON_WORDS) for word in names.split()):
            return "cancel_reason"
        return None

    async def plain_reason(self, wanted: str, field: str, token: str) -> str | None:
        """The code of the one reason `wanted` names exactly."""
        endpoint = (EndpointName.FAILED_CODES if field == "failed_reason"
                    else EndpointName.CANCEL_CODES)
        text = _plain(wanted)
        codes = {
            str(code["reasonCode"])
            for code in await self._catalog(endpoint, token)
            if code.get("reasonCode")
            and text in (_plain(str(code["reasonCode"])), _plain(code.get("description") or ""))
        }
        return codes.pop() if text and len(codes) == 1 else None

    async def prepare_status_update(
        self, request: StatusUpdateInput, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        token = context.access_token
        settings = self._api.settings
        if settings.shipment_id_param is None:
            return _fail("The shipment lookup is not configured.")
        # Everything is read at once rather than one after another. Which
        # reason list applies depends on the new status, so when a reason is
        # given both are loaded meanwhile (they are cached, see `_catalog`).
        lookups: list[Any] = [
            self._api.get(
                EndpointName.SHIPMENT_DETAILS, token,
                {settings.shipment_id_param: request.shipment_id},
            ),
            self._catalog(EndpointName.UPDATE_STATUS_OPTIONS, token),
        ]
        if request.reason is not None:
            lookups += [
                self._prefetch(EndpointName.CANCEL_CODES, token),
                self._prefetch(EndpointName.FAILED_CODES, token),
            ]
        details, status_options, *_ = await asyncio.gather(
            *lookups, return_exceptions=True
        )
        if isinstance(details, DeliverandoNotFoundError):
            return _fail(f"Shipment {request.shipment_id} was not found.")
        for outcome in (details, status_options):
            if isinstance(outcome, DeliverandoAPIError):
                return _fail(str(outcome))
            if isinstance(outcome, BaseException):
                raise outcome
        shipment = details.data
        statuses = [s for s in status_options if s.get("id") not in HIDDEN_STATUS_IDS]
        if not isinstance(shipment, dict) or not shipment:
            return _fail(f"Shipment {request.shipment_id} was not found.")

        wanted = request.status
        if wanted.isdigit():
            status = next((s for s in statuses if str(s.get("id")) == wanted), None)
            candidates: list[dict[str, Any]] = []
        else:
            status, candidates = _match(statuses, wanted, ("enUS", "esCL", "code"))
        if status is None:
            return _not_resolved("status", wanted, candidates, statuses, "enUS", "status")
        status_id = status.get("id")
        status_label = status.get("enUS") or status.get("esCL") or str(status_id)

        reason_code, reason_label = "", None
        description = request.description
        if request.reason is not None:
            failed = status_id == FAILED_STATUS_ID
            endpoint = EndpointName.FAILED_CODES if failed else EndpointName.CANCEL_CODES
            try:
                codes = await self._catalog(endpoint, token)
            except DeliverandoAPIError as exc:
                return _fail(str(exc))
            code, candidates = _match(codes, request.reason, ("reasonCode", "description"))
            if code is not None:
                reason_code = str(code.get("reasonCode") or "")
                reason_label = code.get("description") or reason_code
            elif candidates:
                kind = "failed-delivery reason" if failed else "cancellation reason"
                return _not_resolved(
                    kind, request.reason, candidates, codes, "description",
                    "failed_reason" if failed else "cancel_reason",
                )
            elif not request.description:
                # The reason is optional (as in the web dialog): free text that
                # matches no code becomes the change's description.
                description = request.reason

        update_time = request.update_time or datetime.now()
        payload = {
            "shipmentId": int(request.shipment_id),
            "deliveredPerson": request.delivered_person or "",
            "reasonCode": reason_code,
            "description": description or "",
            "status": status_id,
            "latitude": "" if request.latitude is None else str(request.latitude),
            "longitude": "" if request.longitude is None else str(request.longitude),
            "transportProviderName": request.transport_provider_name or "",
            "driverName": request.driver_name or "",
            "updateTimeStamp": update_time.strftime("%Y-%m-%d %H:%M:%S"),
            "selectedTripId": None,
        }
        summary = {
            "shipmentId": request.shipment_id,
            "currentStatus": shipment.get("statuslabel") or shipment.get("status"),
            "newStatus": status_label,
            "reason": reason_label,
            "description": description,
            "deliveredPerson": request.delivered_person,
            "driverName": request.driver_name,
            "transportProviderName": request.transport_provider_name,
            "updateTime": payload["updateTimeStamp"],
        }
        if str(shipment.get("status")) == str(status_id):
            summary["note"] = "The shipment already has this status."
        summary = {k: v for k, v in summary.items() if v not in (None, "")}
        return self._store(STATUS_UPDATE, payload, summary, context)

    async def _send_status_update(
        self, payload: dict[str, Any], token: str
    ) -> dict[str, Any]:
        files = {
            "payload": ("blob", json.dumps(payload).encode("utf-8"), "application/json")
        }
        result = await self._api.write(
            EndpointName.SHIPMENT_STATUS_UPDATE, token, files=files
        )
        message = result.data.get("message") if isinstance(result.data, dict) else None
        return {
            "ok": True,
            "data": {
                "shipmentId": payload["shipmentId"],
                "message": message or "The shipment status was updated.",
            },
        }

    # -- creation ----------------------------------------------------------- #

    async def prepare_shipment_creation(
        self, request: CreateShipmentInput, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        lookups = _CreationLookups(self, context.access_token)
        try:
            await lookups.load()
            resolved = await self._resolve_shipment(request, lookups)
        except DeliverandoAPIError as exc:
            return _fail(str(exc))
        if isinstance(resolved, dict):
            return resolved
        return self._store(SHIPMENT_CREATE, resolved.pending(), resolved.summary, context)

    async def _resolve_address(
        self, lookups: "_CreationLookups", state_name: str, zone_name: str, end: str
    ) -> tuple[dict[str, Any], dict[str, Any]] | dict[str, Any]:
        """The state and zone the user named, or a `_fail` naming the bad one."""
        prefix = "origin " if end == "origin" else ""
        field_prefix = "origin_" if end == "origin" else ""
        state, candidates = _match(lookups.states, state_name, ("state",))
        if state is None:
            return _not_resolved(
                f"{prefix}state", state_name, candidates, lookups.states, "state",
                f"{field_prefix}state",
            )
        zones = await lookups.zones(state.get("stateId"))
        # Deliverando's look-up/zones returns {"id", "zoneName", "stateId"}.
        zone, candidates = _match(zones, zone_name, ("zoneName", "zone"))
        if zone is None:
            return _not_resolved(
                f"{prefix}zone", zone_name, candidates, zones, "zoneName",
                f"{field_prefix}zone",
            )
        return state, zone

    async def _resolve_shipment(
        self, request: CreateShipmentInput, lookups: "_CreationLookups"
    ) -> "_ResolvedShipment | dict[str, Any]":
        """Match names against Deliverando and build the web page's request.

        Follows `buildShipmentPayload` in the web app's `shipment.component.ts`
        for the request's shipment type. Returns the request and its summary,
        or a `_fail` dict saying what did not match. Deliverando errors are
        raised to the caller.
        """
        code = request.shipment_type
        rule = request.rule
        shipment_type = lookups.shipment_type(code)
        if shipment_type is None:
            names = [t["name"] for t in lookups.shipment_types]
            return _fail(
                f"{rule.name} shipments are not enabled for this account.",
                available=names,
                **{SUGGEST_KEY: _suggest("shipment_type", names)},
            )
        shippers = await lookups.shippers(shipment_type["id"])

        origin_shipper = destination_shipper = None
        if rule.origin_shipper:
            origin_shipper, failure = _pick_shipper(shippers, request.shipper, "shipper")
            if failure:
                return failure
        if rule.destination_shipper:
            destination_shipper, failure = _pick_shipper(
                shippers, request.destination_shipper, "destination shipper"
            )
            if failure:
                return failure
        if (
            origin_shipper and destination_shipper
            and origin_shipper.get("id") == destination_shipper.get("id")
        ):
            return _fail("The origin and destination shippers must be different.")
        if code == SPOT and not shippers:
            return _fail("No shipper of this account is enabled for Spot shipments.")
        # The shipper the shipment is filed under (the web page's ownerShipperId).
        owner = {
            STANDARD: origin_shipper, TRANSFER: origin_shipper,
            REVERSE: destination_shipper, SPOT: shippers[0] if shippers else None,
        }[code]

        destination = origin = None
        if not rule.destination_shipper:
            destination = await self._resolve_address(
                lookups, request.state, request.zone, "destination"
            )
            if isinstance(destination, dict):
                return destination
        if not rule.origin_shipper:
            origin = await self._resolve_address(
                lookups, request.origin_state, request.origin_zone, "origin"
            )
            if isinstance(origin, dict):
                return origin

        # First the web page's weight options, whose value is the packageType
        # id; then, for older input, the shipment-types names ("Pequeño").
        custom_weight_kg = request.custom_weight_kg
        package_types = lookups.package_types
        option = _package_option(request.package_type)
        candidates: list[dict[str, Any]] = []
        package: dict[str, Any] | None
        if option is not None:
            package_id, weight_given = option
            if custom_weight_kg is None:
                custom_weight_kg = weight_given
            package = {"id": package_id}
        elif request.package_type.isdigit():
            package = next(
                (p for p in package_types if str(p.get("id")) == request.package_type),
                None,
            )
        else:
            package = _package_for_weight(package_types, request.package_type)
            if package is None:
                package, candidates = _match(
                    package_types, request.package_type, ("shipmentType",)
                )
        if package is None:
            labels = list(PACKAGE_OPTION_LABELS.values())
            return _fail(
                f"Unknown package type '{request.package_type}'; ask the user for "
                "the total shipment weight.",
                available=labels,
                **{SUGGEST_KEY: _suggest("package_type", labels)},
            )
        package_id = package.get("id")
        package_label = PACKAGE_OPTION_LABELS.get(
            package_id, str(package.get("shipmentType") or package_id)
        )
        custom = package_id == CUSTOM_PACKAGE_TYPE_ID
        if custom and custom_weight_kg is None:
            return _fail("The Custom package type needs custom_weight_kg; ask the user.")
        details = await lookups.package_details(package_id)
        if code != SPOT:
            limit = await lookups.max_packages(owner.get("id"))
            if limit is not None and request.number_of_packages > limit:
                return _fail(
                    f"This shipper allows at most {limit} packages per shipment."
                )

        def times(name: str) -> float | None:
            value = details.get(name)
            if isinstance(value, (int, float)):
                return value * request.number_of_packages
            return None

        # The same-address check of the web page's isSameOriginAndDestination.
        if code == STANDARD and origin_shipper.get("address") and (
            request.address == origin_shipper.get("address")
        ):
            return _fail(
                "The delivery address is the shipper's pick-up address; "
                "they must be different."
            )
        if origin is not None:
            if destination is not None:
                same = (_fold(request.origin_address) == _fold(request.address)
                        and origin[1].get("id") == destination[1].get("id"))
            else:
                same = (
                    _fold(request.origin_address)
                    == _fold(str(destination_shipper.get("address") or ""))
                    and origin[1].get("id")
                    == _first_set(destination_shipper, "stateZoneId", "zoneId")
                )
            if same:
                return _fail(
                    "The pick-up and delivery addresses are the same; they must differ."
                )

        window = rule.delivery_window
        payload = _empty_shipment()
        payload.update(
            {
                "shipmentType": shipment_type["name"],
                "shipmentTypeId": shipment_type["id"],
                "shipperId": owner.get("id"),
                "entityId": owner.get("entityId") or "",
                "customerOrder": request.customer_order,
                "customerRef1": request.customer_ref1 or "",
                "customerRef2": request.customer_ref2 or "",
                "emailFlag": "1" if request.notify_by_email else "0",
                "phoneFlag": "1" if request.notify_by_phone else "0",
                "splDeliveryInstructions": request.delivery_instructions or "",
                "numberOfPackages": request.number_of_packages,
                "packageType": package_id,
                # As on the web page: the package type id doubles as the
                # weight band, unless the type is Custom.
                "weight": custom_weight_kg if custom else package_id,
                "customWeight": custom_weight_kg if custom else None,
                "cost": times("cost"),
                "volume": times("volume"),
                "deliverDate": _calendar_date(request.pickup_date),
                # The page clears the window for every type but Standard.
                "deliveryStartTime": (request.delivery_start_time or "") if window else None,
                "deliveryEndTime": (request.delivery_end_time or "") if window else None,
                "deliverAttempts": "1",
                "status": "1",
            }
        )

        if destination_shipper is None:
            # Recipient and address as the user entered them (Standard, Spot).
            state, zone = destination
            payload.update({
                "recpName": request.recipient_first_name,
                "recpLastName": request.recipient_last_name,
                "recpCompanyName": request.recipient_company or "",
                "recpNotificationEmail": request.recipient_email or "",
                "recpNotificationPhone": request.recipient_phone,
                "address": request.address,
                "addressAdditionalLine": request.address_line_2 or "",
                "addressCity": request.city or "",
                "addressZipCode": request.zip_code or "",
                "addressState": state.get("state") or "",
                "addressZone": zone.get("zoneName") or zone.get("zone") or "",
                "stateId": state.get("stateId"),
                "stateZoneId": zone.get("id"),
            })
        else:
            # Transfer and Reverse: the destination shipper is the recipient
            # (the web page's setConsignee) and its address the destination.
            if request.notify_by_email and not destination_shipper.get("recpNotificationEmail"):
                return _fail(
                    "The destination shipper has no notification email, so the "
                    "recipient cannot be notified by email."
                )
            payload.update({
                "recpName": destination_shipper.get("recpName") or "",
                "recpLastName": destination_shipper.get("recpLastName") or "",
                "recpCompanyName": destination_shipper.get("companyShortName") or "",
                "recpNotificationEmail": destination_shipper.get("recpNotificationEmail") or "",
                "recpNotificationPhone": destination_shipper.get("recpNotificationPhone") or "",
                "address": destination_shipper.get("address") or "",
                "addressAdditionalLine": destination_shipper.get("addressAdditionalLine") or "",
                "addressCity": destination_shipper.get("addressCity") or "",
                "addressZipCode": destination_shipper.get("addressZipCode") or "",
                "addressState": destination_shipper.get("addressState") or "",
                "addressZone": destination_shipper.get("addressZone") or "",
                "geocodingId": destination_shipper.get("geocodingId"),
            })
        if code == TRANSFER:
            # buildTransferPayload
            payload.update({
                "destinationShipperId": destination_shipper.get("id"),
                "splDeliveryInstructions": "",
                "stateId": destination_shipper.get("stateId"),
                "stateZoneId": _first_set(destination_shipper, "zoneId", "stateZoneId"),
            })
        if origin is not None:
            # Spot and Reverse: the sender and pick-up address entered by the user.
            origin_state, origin_zone = origin
            payload["originSender"] = {
                "originStateId": origin_state.get("stateId"),
                "originZoneId": origin_zone.get("id"),
                "originCity": request.origin_city or "",
                "originZipCode": request.origin_zip_code or "",
                "originAddress": request.origin_address,
                "originAddressAdditionalLine": request.origin_address_line_2 or "",
                "originDeliveryInstructions": request.origin_instructions or "",
                "originGeocodingId": None,
                "senderFirstName": request.sender_first_name,
                "senderLastName": request.sender_last_name,
                "senderEmail": request.sender_email or "",
                "senderPhone": request.sender_phone,
                "senderCompanyName": request.sender_company or "",
            }
            payload["senderEmailFlag"] = "1" if request.sender_email else "0"
            payload["senderPhoneFlag"] = "1"
        else:
            # The sender is the origin shipper's own contact.
            payload["senderEmailFlag"] = (
                "1" if origin_shipper.get("recpNotificationEmail") else "0"
            )
            payload["senderPhoneFlag"] = (
                "1" if origin_shipper.get("recpNotificationPhone") else "0"
            )
        if code == REVERSE:
            # buildReversePayload: state and zone ids are the origin's; the
            # delivery instructions default to the shipper's own.
            payload.update({
                "shipperName": destination_shipper.get("name") or "",
                "stateId": origin[0].get("stateId"),
                "stateZoneId": origin[1].get("id"),
                "splDeliveryInstructions": (
                    request.delivery_instructions
                    or destination_shipper.get("specialPickUpInstructions") or ""
                ),
            })
        if code == SPOT:
            # The web page drops shipperId and files the shipment under the
            # account (entityId) of the first shipper enabled for Spot.
            del payload["shipperId"]

        recipient = _one_line(payload["recpName"], payload["recpLastName"]) or None
        destination_text = _one_line(
            payload["address"], payload["addressAdditionalLine"], payload["addressCity"]
        )
        packages = f"{request.number_of_packages} x {package_label}"
        summary = {
            "shipmentType": shipment_type["name"],
            "shipper": origin_shipper["label"] if origin_shipper else None,
            "destinationShipper": (
                destination_shipper["label"] if destination_shipper else None
            ),
            "customerOrder": request.customer_order,
            "sender": (
                _one_line(request.sender_first_name, request.sender_last_name,
                          request.sender_company, request.sender_phone,
                          request.sender_email)
                if origin else None
            ),
            "pickupAddress": (
                _one_line(request.origin_address, request.origin_address_line_2,
                          request.origin_city, origin[1].get("zoneName"),
                          origin[0].get("state"))
                if origin else None
            ),
            "recipient": recipient,
            "recipientCompany": payload["recpCompanyName"],
            "phone": payload["recpNotificationPhone"],
            "email": payload["recpNotificationEmail"],
            "address": destination_text,
            "zone": payload["addressZone"],
            "state": payload["addressState"],
            "zipCode": payload["addressZipCode"],
            "packages": packages,
            "customWeightKg": custom_weight_kg if custom else None,
            "pickupDate": payload["deliverDate"],
            "deliveryWindow": (
                f"{request.delivery_start_time}-{request.delivery_end_time}"
                if request.delivery_start_time else None
            ),
            "customerRef1": request.customer_ref1,
            "customerRef2": request.customer_ref2,
            "instructions": payload["splDeliveryInstructions"],
            "pickupInstructions": request.origin_instructions if origin else None,
            "notifyByEmail": request.notify_by_email,
            "notifyByPhone": request.notify_by_phone,
            "cost": payload["cost"],
        }
        summary = {k: v for k, v in summary.items() if v not in (None, "")}
        brief = {
            "type": shipment_type["name"],
            "customerOrder": request.customer_order,
            "recipient": recipient or payload["recpCompanyName"],
            "zone": payload["addressZone"],
            "packages": packages,
            "pickupDate": payload["deliverDate"],
        }
        return _ResolvedShipment(
            payload=payload,
            geocode_destination=destination_shipper is None,
            summary=summary,
            brief=brief,
        )

    # -- creation from an uploaded file ------------------------------------- #

    async def prepare_uploaded_shipments(
        self, request: UploadedShipmentsInput, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        sheet = context.uploads.get(context.thread_id)
        if sheet is None:
            return _fail(
                "No spreadsheet has been uploaded in this conversation, or it "
                "expired. Ask the user to attach the file again."
            )
        fill = request.fill_missing.model_dump(exclude_none=True) if request.fill_missing else {}
        override = request.override.model_dump(exclude_none=True) if request.override else {}

        lookups = _CreationLookups(self, context.access_token)
        try:
            await lookups.load()
        except DeliverandoAPIError as exc:
            return _fail(str(exc))

        ready: list[tuple[int, _ResolvedShipment]] = []
        problems: list[dict[str, Any]] = []
        orders_seen: dict[str, int] = {}
        # A one-row file works as a filled-in form: offer its bad value's options.
        suggestion: Suggestions | None = None
        for row in sheet.rows:
            values = dict(row.values)
            for key, value in fill.items():
                if values.get(key) in (None, ""):
                    values[key] = value
            values.update(override)
            try:
                shipment = CreateShipmentInput(**values)
            except ValidationError as exc:
                problems.append({"row": row.number, "error": _validation_message(exc)})
                continue
            order_key = _fold(shipment.customer_order)
            if order_key in orders_seen:
                problems.append({
                    "row": row.number,
                    "error": f"Customer order {shipment.customer_order} repeats row "
                             f"{orders_seen[order_key]}.",
                })
                continue
            orders_seen[order_key] = row.number
            try:
                resolved = await self._resolve_shipment(shipment, lookups)
            except DeliverandoAPIError as exc:
                return _fail(str(exc))
            if isinstance(resolved, dict):
                problems.append(_row_problem(row.number, resolved))
                if len(sheet.rows) == 1:
                    suggestion = resolved.get(SUGGEST_KEY)
                continue
            ready.append((row.number, resolved))

        overview: dict[str, Any] = {
            "file": sheet.file_name,
            "rowsInFile": len(sheet.rows),
            "ready": len(ready),
            "withProblems": len(problems),
        }
        if problems:
            overview["problems"] = problems[:_MAX_LISTED_PROBLEMS]
            if len(problems) > _MAX_LISTED_PROBLEMS:
                overview["moreProblems"] = len(problems) - _MAX_LISTED_PROBLEMS
        if not ready:
            failure = _fail(
                "None of the rows can be created yet; nothing was prepared.", **overview
            )
            if suggestion is not None:
                failure[SUGGEST_KEY] = suggestion
            return failure

        if len(sheet.rows) == 1:
            overview["shipment"] = ready[0][1].summary
        else:
            overview["shipments"] = [
                {"row": number, **resolved.brief}
                for number, resolved in ready[:_MAX_PREVIEW_SHIPMENTS]
            ]
            if len(ready) > _MAX_PREVIEW_SHIPMENTS:
                overview["moreShipments"] = len(ready) - _MAX_PREVIEW_SHIPMENTS
        if problems:
            overview["note"] = (
                "Confirming creates only the ready rows. Rows with problems are "
                "skipped unless the user gives the missing values or fixes the file."
            )
        payload = {
            "file": sheet.file_name,
            "rows": [{"row": number, **r.pending()} for number, r in ready],
        }
        return self._store(BULK_CREATE, payload, overview, context)

    async def _send_shipments(
        self, payload: dict[str, Any], token: str
    ) -> dict[str, Any]:
        """Addresses are checked ahead of the saves, so a save never waits for
        one while others are ready; the new numbers are looked up at the end.
        """
        saving = asyncio.Semaphore(BULK_CONCURRENCY)
        reading = asyncio.Semaphore(BULK_READ_CONCURRENCY)
        total = len(payload["rows"])
        finished = 0
        report_progress("creating_shipments", 0, total)
        checks: dict[tuple[str, Any], asyncio.Task[dict[str, Any]]] = {}

        async def limited(address: str, zone_id: Any) -> dict[str, Any]:
            async with reading:
                return await self._geocode(address, zone_id, token)

        async def geocode(address: str, zone_id: Any) -> dict[str, Any]:
            # Rows often share an address, e.g. where they are picked up.
            key = (address, zone_id)
            if key not in checks:
                checks[key] = asyncio.create_task(limited(address, zone_id))
            return await checks[key]

        async def send(item: dict[str, Any]) -> dict[str, Any]:
            nonlocal finished
            order = item["payload"]["customerOrder"]
            try:
                checked = await self._check_addresses(item, geocode)
                if "ok" in checked:
                    result = checked
                else:
                    async with saving:
                        result = await self._save_shipment(checked, token)
            except DeliverandoRejectedError as exc:
                result = _fail(f"Deliverando refused it: {exc}")
            except DeliverandoAPIError as exc:
                result = _fail(f"{exc} The outcome is unknown; check before retrying.")
            finished += 1
            report_progress("creating_shipments", finished, total)
            if result.get("ok"):
                return {"row": item["row"], "created": True, **result["data"]}
            return {"row": item["row"], "created": False, "customerOrder": order,
                    "error": result.get("error")}

        results = await asyncio.gather(*(send(item) for item in payload["rows"]))
        created: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []
        for result in results:
            (created if result.pop("created") else failed).append(result)
        await self._add_numbers(created[:_MAX_REPORTED_RESULTS], reading, token)
        data: dict[str, Any] = {
            "file": payload["file"],
            "created": len(created),
            "failed": len(failed),
            "createdShipments": created[:_MAX_REPORTED_RESULTS],
            "failedRows": failed[:_MAX_REPORTED_RESULTS],
        }
        if not created:
            return _fail("No shipments were created.", **data)
        return {"ok": True, "data": data}

    async def _geocode(
        self, address: str, zone_id: Any, token: str
    ) -> dict[str, Any]:
        result = await self._api.search(
            EndpointName.GEOCODE_ADDRESS, token, {"address": address, "zoneId": zone_id}
        )
        return result.data if isinstance(result.data, dict) else {}

    async def _send_shipment(
        self, pending: dict[str, Any], token: str
    ) -> dict[str, Any]:
        checked = await self._check_addresses(
            pending, lambda address, zone_id: self._geocode(address, zone_id, token)
        )
        if "ok" in checked:
            return checked
        result = await self._save_shipment(checked, token)
        shipment_id = await self._find_created(result["data"]["customerOrder"], token)
        if shipment_id is not None:
            result["data"]["shipmentId"] = shipment_id
        return result

    async def _check_addresses(
        self,
        pending: dict[str, Any],
        geocode: Callable[[str, Any], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        """Geocode as the web page does for the type.

        Returns the shipment to save, or a `_fail`. The shipment is activated
        when every address that needed geocoding was fully verified (the
        page's handleShipmentGeocodeResults).
        """
        payload = dict(pending["payload"])
        destination_ok = payload.get("geocodingId") is not None
        if pending.get("geocodeDestination"):
            result = await geocode(payload["address"], payload["stateZoneId"])
            if result.get("status") == GEOCODE_PARTIAL:
                return _fail(
                    "Deliverando could only partly verify the delivery address, so the "
                    "shipment was not created. Ask the user to check the street, "
                    "number and zone, then prepare it again."
                )
            destination_ok = result.get("status") == GEOCODE_OK
            if destination_ok:
                payload["geocodingId"] = result.get("geocodingId")
        origin_ok = True
        if payload.get("originSender"):
            origin = dict(payload["originSender"])
            result = await geocode(origin["originAddress"], origin["originZoneId"])
            if result.get("status") == GEOCODE_PARTIAL:
                return _fail(
                    "Deliverando could only partly verify the pick-up address, so the "
                    "shipment was not created. Ask the user to check the street, "
                    "number and zone, then prepare it again."
                )
            origin_ok = result.get("status") == GEOCODE_OK
            origin["originGeocodingId"] = result.get("geocodingId") if origin_ok else None
            payload["originSender"] = origin
        return {"payload": payload, "activate": destination_ok and origin_ok}

    async def _save_shipment(
        self, checked: dict[str, Any], token: str
    ) -> dict[str, Any]:
        payload = checked["payload"]
        payload["createdDate"] = _gmt_now()
        if checked["activate"]:
            payload["activationDate"] = _gmt_now()
        await self._api.write(EndpointName.SHIPMENT_CREATE, token, json=payload)
        return {"ok": True, "data": {
            "customerOrder": payload["customerOrder"],
            "activated": payload["activationDate"] != "",
        }}

    async def _add_numbers(
        self, created: list[dict[str, Any]], reading: asyncio.Semaphore, token: str
    ) -> None:
        """Best effort: the new shipments' numbers, from one list of the newest.

        Any not in it (others were creating shipments too) is looked up alone.
        """
        numbers: dict[str, Any] = {}
        if len(created) > 1:
            body = _default_list_body()
            body.update({"maxResults": 2 * len(created), "isSort": True,
                         "sortOrder": -1, "sortColumn": "shipmentId"})
            try:
                result = await self._api.search(EndpointName.SHIPMENT_LIST, token, body)
            except DeliverandoAPIError:
                result = None
            data = result.data if result is not None else None
            shipments = data.get("shipments") if isinstance(data, dict) else None
            for shipment in shipments or []:
                if isinstance(shipment, dict) and shipment.get("customerOrder"):
                    # Newest first: an older one with the same order is not it.
                    numbers.setdefault(shipment["customerOrder"], shipment.get("shipmentId"))

        async def add(entry: dict[str, Any]) -> None:
            number = numbers.get(entry["customerOrder"])
            if number is None:
                async with reading:
                    number = await self._find_created(entry["customerOrder"], token)
            if number is not None:
                entry["shipmentId"] = number

        await asyncio.gather(*(add(entry) for entry in created))

    async def _find_created(self, customer_order: str, token: str) -> Any:
        """Best effort: the save endpoint returns no id, so look it up."""
        body = _default_list_body()
        body.update(
            {"order": customer_order, "maxResults": 1, "isSort": True,
             "sortOrder": -1, "sortColumn": "shipmentId"}
        )
        try:
            result = await self._api.search(EndpointName.SHIPMENT_LIST, token, body)
        except DeliverandoAPIError:
            return None
        shipments = (result.data or {}).get("shipments") if isinstance(result.data, dict) else None
        if shipments and isinstance(shipments[0], dict):
            return shipments[0].get("shipmentId")
        return None

    # -- options to pick from ----------------------------------------------- #

    async def field_options(
        self, request: FieldOptionsInput, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        """The valid values for a field, also offered to the user as buttons."""
        try:
            values = await self._option_values(request, context.access_token)
        except DeliverandoAPIError as exc:
            return _fail(str(exc))
        if isinstance(values, dict):
            return values
        if request.query:
            query = _fold(request.query)
            narrowed = [v for v in values if query in _fold(_option_label(request.field, v))]
            values = narrowed or values
        if not values:
            return _fail(f"There are no options for {request.field}.")
        suggestion = _suggest(request.field, values)
        return {
            "ok": True,
            "field": request.field,
            "total": len(values),
            "options": [o.label for o in suggestion.options[:_MAX_LISTED_OPTIONS]],
            "note": "The user sees these options as buttons; name only a few of them.",
            SUGGEST_KEY: suggestion,
        }

    async def option_values(
        self, request: FieldOptionsInput, token: str
    ) -> list[str] | dict[str, Any]:
        """Every valid value for a field, for the web form's lists, or a `_fail`.

        Deliverando errors are raised, so the caller can tell an expired
        session apart from a list that cannot be read.
        """
        return await self._option_values(request, token)

    async def _option_values(
        self, request: FieldOptionsInput, token: str
    ) -> list[str] | dict[str, Any]:
        """Values as the prepare tools accept them, or a `_fail`."""
        field_name = request.field
        static = {
            "number_of_packages": [str(n) for n in range(1, 7)],
            "delivery_start_time": list(DELIVERY_START_TIMES),
            "delivery_end_time": list(DELIVERY_END_TIMES),
        }
        if field_name in static:
            return static[field_name]
        if field_name == "status":
            statuses = await self._catalog(EndpointName.UPDATE_STATUS_OPTIONS, token)
            return _values(
                [s for s in statuses if s.get("id") not in HIDDEN_STATUS_IDS], "enUS"
            )
        if field_name in {"failed_reason", "cancel_reason"}:
            endpoint = (EndpointName.FAILED_CODES if field_name == "failed_reason"
                        else EndpointName.CANCEL_CODES)
            return _values(await self._catalog(endpoint, token), "description")

        lookups = _CreationLookups(self, token)
        if field_name == "shipment_type":
            return [t["name"] for t in await lookups._load_shipment_types()]
        if field_name == "package_type":
            return list(PACKAGE_OPTION_LABELS.values())
        if field_name in {"shipper", "destination_shipper"}:
            return await self._shipper_values(lookups, request.shipment_type)
        lookups.states = await self._list(EndpointName.STATES, token)
        if field_name in {"state", "origin_state"}:
            return _values(lookups.states, "state")
        # zone / origin_zone: the zones of the region given.
        state_field = "origin_state" if field_name == "origin_zone" else "state"
        if not request.state:
            return _fail(
                "Zones depend on the region: ask for the region first.",
                **{SUGGEST_KEY: _suggest(state_field, _values(lookups.states, "state"))},
            )
        state, candidates = _match(lookups.states, request.state, ("state",))
        if state is None:
            return _not_resolved(
                "state", request.state, candidates, lookups.states, "state", state_field
            )
        return _values(await lookups.zones(state.get("stateId")), "zoneName")

    async def _shipper_values(
        self, lookups: "_CreationLookups", shipment_type: str | None
    ) -> list[str] | dict[str, Any]:
        try:
            code = shipment_type_code(shipment_type)
        except ValueError as exc:
            return _fail(str(exc))
        lookups.shipment_types = await lookups._load_shipment_types()
        enabled = lookups.shipment_type(code)
        if enabled is None:
            return _fail(
                f"{SHIPMENT_TYPE_RULES[code].name} shipments are not enabled for this account."
            )
        return _values(await lookups.shippers(enabled["id"]), "label")

    # -- confirmation ------------------------------------------------------- #

    async def confirm(
        self, confirmation_id: str, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        store = context.pending_actions
        action = store.get(confirmation_id, context.thread_id)
        if action is None:
            return _fail(
                "There is no pending action with that confirmation id in this "
                "conversation (it may have expired or been replaced). Prepare it again."
            )
        if action.turn_id == context.turn_id:
            return _fail(
                "The user has not confirmed yet. Show them the summary and wait "
                "for their answer before calling confirm_shipment_action."
            )
        # Remove before sending, so a repeated "yes" can never send it twice.
        store.pop(confirmation_id, context.thread_id)
        result = await self._carry_out(action, context)
        block = result_block(action.kind, result)
        if block is not None:
            context.display.add(context.thread_id, context.turn_id, block)
        return result

    async def _carry_out(
        self, action: PendingAction, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        try:
            if action.kind == STATUS_UPDATE:
                report_progress("updating_status")
                return await self._send_status_update(action.payload, context.access_token)
            if action.kind == BULK_CREATE:
                return await self._send_shipments(action.payload, context.access_token)
            report_progress("creating_shipment")
            return await self._send_shipment(action.payload, context.access_token)
        except DeliverandoRejectedError as exc:
            return _fail(f"Deliverando refused the request: {exc}")
        except DeliverandoAPIError as exc:
            return _fail(
                f"{exc} The outcome is unknown; check the shipment before retrying."
            )


def _empty_shipment() -> dict[str, Any]:
    """The web page's blank `ShipmentCreate` object."""
    blank: dict[str, Any] = {
        key: "" for key in (
            "shipmentId", "customerOrder", "transportOrder", "customerRef1",
            "customerRef2", "recpName1", "recpName2", "recpLastName1",
            "recpLastName2", "recpName", "recpLastName", "recpCompanyName",
            "recpVIP", "recpNotificationEmail", "recpNotificationPhone", "address",
            "activationDate", "addressNumber", "addressAdditionalLine",
            "addressState", "addressCity", "addressZone", "addressZipCode",
            "deliverDate", "pickUpDate", "deliveryDateString", "deliveryStartTime",
            "deliveryEndTime", "size", "temperature", "shipmentType", "fragile",
            "emailFlag", "phoneFlag", "splDeliveryInstructions", "entityId",
            "shipperName", "deliverAttempts", "status", "statusChangeReason",
            "failedCode", "failedDescription", "createdDate", "pickUpAddress",
        )
    }
    blank.update(
        {
            key: None for key in (
                "shipperId", "geocodingId", "numberOfPackages", "weight",
                "chargeableWeight", "cost", "volume", "packageType", "stateId",
                "stateZoneId", "customWeight", "sendEmailNotification",
            )
        }
    )
    return blank


async def shipment_type_options(api: DeliverandoAPIService, token: str) -> Suggestions:
    """The shipment types enabled for this account, as buttons to pick from.

    If they cannot be read, all four are offered: the prepare step still
    refuses a type the account cannot use, and lists the ones it can.
    """
    lookups = _CreationLookups(ShipmentActionTools(api), token)
    try:
        types = await lookups._load_shipment_types()
    except DeliverandoAPIError:
        types = []
    names = [t["name"] for t in types] or [r.name for r in SHIPMENT_TYPE_RULES.values()]
    return _suggest("shipment_type", names)


def create_shipment_action_tools(
    api: DeliverandoAPIService, actions: ShipmentActionTools | None = None
) -> list[BaseTool]:
    """Write tools for the configured write endpoints; none if none configured."""
    settings = api.settings
    actions = actions or ShipmentActionTools(api)
    tools: list[BaseTool] = []

    @tool(args_schema=StatusUpdateInput)
    async def prepare_shipment_status_update(
        runtime: ToolRuntime[AgentRuntimeContext], **fields: Any
    ) -> dict[str, Any]:
        """Prepare a status change for one shipment and return a summary to confirm.

        Nothing is changed until the user confirms and confirm_shipment_action runs.
        """
        return _hand_over(
            await actions.prepare_status_update(StatusUpdateInput(**fields), runtime.context),
            runtime.context,
        )

    @tool(args_schema=CreateShipmentInput)
    async def prepare_shipment_creation(
        runtime: ToolRuntime[AgentRuntimeContext], **fields: Any
    ) -> dict[str, Any]:
        """Prepare a new shipment and return a summary to confirm.

        Nothing is created until the user confirms and confirm_shipment_action runs.
        """
        return _hand_over(
            await actions.prepare_shipment_creation(
                CreateShipmentInput(**fields), runtime.context
            ),
            runtime.context,
        )

    @tool(args_schema=UploadedShipmentsInput)
    async def prepare_shipments_from_upload(
        runtime: ToolRuntime[AgentRuntimeContext], **fields: Any
    ) -> dict[str, Any]:
        """Prepare shipments from the spreadsheet the user uploaded and return a summary to confirm.

        Reads every row of the file, checks it like a single shipment and
        reports which rows are ready and which have problems. Nothing is
        created until the user confirms and confirm_shipment_action runs.
        """
        return _hand_over(
            await actions.prepare_uploaded_shipments(
                UploadedShipmentsInput(**fields), runtime.context
            ),
            runtime.context,
        )

    @tool(args_schema=FieldOptionsInput)
    async def get_field_options(
        runtime: ToolRuntime[AgentRuntimeContext], **fields: Any
    ) -> dict[str, Any]:
        """List the valid values for a field you are about to ask the user for.

        The user also gets them as buttons to click, so they can pick instead
        of typing. Use it for a shipment type, shipper, region, zone, package
        type, number of packages, delivery window hours, status or reason the
        user has not given yet. Changes nothing.
        """
        return _hand_over(
            await actions.field_options(FieldOptionsInput(**fields), runtime.context),
            runtime.context,
            resolves=False,
        )

    @tool(args_schema=ConfirmActionInput)
    async def confirm_shipment_action(
        confirmation_id: str, runtime: ToolRuntime[AgentRuntimeContext]
    ) -> dict[str, Any]:
        """Carry out a prepared action after the user explicitly confirmed it."""
        return await actions.confirm(confirmation_id, runtime.context)

    if settings.status_update_enabled:
        tools.append(prepare_shipment_status_update)
    if settings.shipment_create_enabled:
        tools.append(prepare_shipment_creation)
        tools.append(prepare_shipments_from_upload)
    if tools:
        tools.append(get_field_options)
        tools.append(confirm_shipment_action)
    return tools


def _hand_over(
    result: dict[str, Any], context: AgentRuntimeContext, *, resolves: bool = True
) -> dict[str, Any]:
    """Move a result's button options to the turn's suggestions; return the rest.

    A successful prepare (`resolves`) means the value was settled after all,
    so options offered earlier in the turn are withdrawn.
    """
    suggestion = result.pop(SUGGEST_KEY, None)
    if isinstance(suggestion, Suggestions):
        context.suggestions.put(context.thread_id, context.turn_id, suggestion)
    elif resolves and result.get("ok"):
        context.suggestions.clear(context.thread_id, context.turn_id)
    return result
