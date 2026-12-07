"""Write tools: change a shipment's status and create a shipment.

Both follow the web app's own requests:
- status change: the "Update shipment status" dialog
  (`update-shipment-status-dialog.component.ts`), a multipart POST whose
  `payload` part is the dialog's form value as JSON;
- creation: the "Create shipment" page (`shipment.component.ts`), which
  geocodes the address and then POSTs the shipment to `shipment/save`.

Every write takes two steps. `prepare_*` checks and resolves the user's input
against Deliverando, stores the exact request and returns a summary with a
confirmation id; `confirm_shipment_action` sends it once the user has agreed
in a later message (see `app.agent.pending_actions`).
"""

from datetime import date, datetime, timezone
import json
import re
from typing import Any, Literal
import unicodedata

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolRuntime
from pydantic import BaseModel, Field, field_validator, model_validator

from app.agent.context import AgentRuntimeContext
from app.agent.pending_actions import PendingAction
from app.services.deliverando_api import (
    DeliverandoAPIError,
    DeliverandoAPIService,
    DeliverandoNotFoundError,
    DeliverandoRejectedError,
    EndpointName,
)
from app.tools.shipment_tools import ShipmentIdInput, _default_list_body

STATUS_UPDATE = "update_shipment_status"
SHIPMENT_CREATE = "create_shipment"

# Status 11 is hidden from every status picker in the web app.
HIDDEN_STATUS_IDS = {11}
FAILED_STATUS_ID = 7
CUSTOM_PACKAGE_TYPE_ID = 5
GEOCODE_OK = "OK"
GEOCODE_PARTIAL = "PARTIALLY_NORMALIZED"
DELIVERY_START_TIMES = tuple(f"{hour}:00" for hour in range(10, 17))
DELIVERY_END_TIMES = tuple(f"{hour}:00" for hour in range(15, 22))
SHIPMENT_TYPES = ("Delivery", "Express", "Reverse")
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


class CreateShipmentInput(BaseModel):
    shipper: str = Field(
        min_length=1, max_length=150,
        description="Shipper name, company short name, or shipper id.",
    )
    customer_order: str = Field(
        min_length=1, max_length=100, description="Customer order number."
    )
    recipient_first_name: str = Field(min_length=1, max_length=100)
    recipient_last_name: str = Field(min_length=1, max_length=100)
    recipient_phone: str = Field(
        min_length=9, max_length=16,
        description="Recipient phone in international format, e.g. +56912345678.",
    )
    recipient_email: str | None = Field(default=None, max_length=320)
    recipient_company: str | None = Field(default=None, max_length=150)
    state: str = Field(min_length=1, max_length=100, description="Region / state.")
    zone: str = Field(
        min_length=1, max_length=100, description="Zone (comuna) within the state."
    )
    address: str = Field(
        min_length=3, max_length=300, description="Street and number."
    )
    address_line_2: str | None = Field(
        default=None, max_length=200, description="Apartment, floor, etc."
    )
    city: str | None = Field(default=None, max_length=100)
    zip_code: str | None = Field(default=None, max_length=20)
    package_type: str = Field(
        min_length=1, max_length=100, description="Package type name or id."
    )
    number_of_packages: int = Field(default=1, ge=1, le=6)
    custom_weight_kg: float | None = Field(
        default=None, ge=1, le=10000,
        description="Weight in kg; required only for the Custom package type.",
    )
    pickup_date: date = Field(description="Pick-up date (today or later).")
    delivery_start_time: str | None = Field(
        default=None, description="Window start: one of 10:00 to 16:00."
    )
    delivery_end_time: str | None = Field(
        default=None, description="Window end: one of 15:00 to 21:00."
    )
    shipment_type: Literal["Delivery", "Express", "Reverse"] = "Delivery"
    customer_ref1: str | None = Field(default=None, max_length=100)
    customer_ref2: str | None = Field(default=None, max_length=100)
    delivery_instructions: str | None = Field(default=None, max_length=500)
    notify_by_email: bool = False
    notify_by_phone: bool = False

    @field_validator(
        "shipper", "customer_order", "recipient_first_name", "recipient_last_name",
        "recipient_email", "recipient_company", "state", "zone", "address",
        "address_line_2", "city", "zip_code", "package_type", "customer_ref1",
        "customer_ref2", "delivery_instructions", "delivery_start_time",
        "delivery_end_time",
    )
    @classmethod
    def strip_text(cls, value: str | None) -> str | None:
        return _clean(value)

    @field_validator("recipient_phone")
    @classmethod
    def check_phone(cls, value: str) -> str:
        value = re.sub(r"[\s\-()]", "", value)
        if not _PHONE.match(value):
            raise ValueError("recipient_phone must look like +56912345678")
        return value

    @field_validator("recipient_email")
    @classmethod
    def check_email(cls, value: str | None) -> str | None:
        if value is not None and not _EMAIL.match(value):
            raise ValueError("recipient_email is not a valid email address")
        return value

    @field_validator("pickup_date")
    @classmethod
    def not_in_past(cls, value: date) -> date:
        if value < date.today():
            raise ValueError("pickup_date cannot be in the past")
        return value

    @model_validator(mode="after")
    def check_window(self) -> "CreateShipmentInput":
        start, end = self.delivery_start_time, self.delivery_end_time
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
        if self.notify_by_email and not self.recipient_email:
            raise ValueError("notify_by_email needs recipient_email")
        self.delivery_start_time, self.delivery_end_time = start, end
        return self


class ConfirmActionInput(BaseModel):
    confirmation_id: str = Field(
        min_length=4, max_length=16,
        description="The confirmation_id returned by a prepare_* tool.",
    )


def _hour(value: str) -> str:
    """Normalise '10', '10:00', '10.00' or '10 am' to the web app's 'H:00'."""
    match = re.match(r"^\s*(\d{1,2})(?:[:.]00)?\s*$", value)
    if not match:
        raise ValueError(f"'{value}' is not a whole hour like 10:00")
    return f"{int(match.group(1))}:00"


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


def _match(
    options: list[dict[str, Any]], wanted: str, keys: tuple[str, ...]
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Exact (case-insensitive) match on any key, else a unique partial match.

    Returns the match, or None plus the candidates that partially matched.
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
    return None, partial


def _labels(options: list[dict[str, Any]], key: str) -> list[str]:
    labels = [str(o[key]) for o in options if o.get(key) not in (None, "")]
    return labels[:_MAX_LISTED_OPTIONS]


def _not_resolved(
    what: str, wanted: str, candidates: list[dict[str, Any]],
    options: list[dict[str, Any]], key: str,
) -> dict[str, Any]:
    if candidates:
        return _fail(
            f"'{wanted}' matches more than one {what}; ask the user which one.",
            candidates=_labels(candidates, key),
        )
    return _fail(f"Unknown {what} '{wanted}'.", available=_labels(options, key))


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #


class ShipmentActionTools:
    def __init__(self, api: DeliverandoAPIService) -> None:
        self._api = api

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
        return {
            "ok": True,
            "confirmation_id": confirmation_id,
            "action": kind,
            "summary": summary,
            "next_step": NEXT_STEP,
        }

    # -- status change ------------------------------------------------------ #

    async def prepare_status_update(
        self, request: StatusUpdateInput, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        token = context.access_token
        settings = self._api.settings
        if settings.shipment_id_param is None:
            return _fail("The shipment lookup is not configured.")
        try:
            shipment = (
                await self._api.get(
                    EndpointName.SHIPMENT_DETAILS, token,
                    {settings.shipment_id_param: request.shipment_id},
                )
            ).data
            statuses = [
                s for s in await self._list(EndpointName.UPDATE_STATUS_OPTIONS, token)
                if s.get("id") not in HIDDEN_STATUS_IDS
            ]
        except DeliverandoNotFoundError:
            return _fail(f"Shipment {request.shipment_id} was not found.")
        except DeliverandoAPIError as exc:
            return _fail(str(exc))
        if not isinstance(shipment, dict) or not shipment:
            return _fail(f"Shipment {request.shipment_id} was not found.")

        wanted = request.status
        if wanted.isdigit():
            status = next((s for s in statuses if str(s.get("id")) == wanted), None)
            candidates: list[dict[str, Any]] = []
        else:
            status, candidates = _match(statuses, wanted, ("enUS", "esCL", "code"))
        if status is None:
            return _not_resolved("status", wanted, candidates, statuses, "enUS")
        status_id = status.get("id")
        status_label = status.get("enUS") or status.get("esCL") or str(status_id)

        reason_code, reason_label = "", None
        description = request.description
        if request.reason is not None:
            failed = status_id == FAILED_STATUS_ID
            endpoint = EndpointName.FAILED_CODES if failed else EndpointName.CANCEL_CODES
            try:
                codes = await self._list(endpoint, token)
            except DeliverandoAPIError as exc:
                return _fail(str(exc))
            code, candidates = _match(codes, request.reason, ("reasonCode", "description"))
            if code is not None:
                reason_code = str(code.get("reasonCode") or "")
                reason_label = code.get("description") or reason_code
            elif candidates:
                kind = "failed-delivery reason" if failed else "cancellation reason"
                return _not_resolved(kind, request.reason, candidates, codes, "description")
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
        token = context.access_token
        try:
            shippers = await self._list(EndpointName.SHIPPERS, token)
            states = await self._list(EndpointName.STATES, token)
            package_types = await self._list(EndpointName.PACKAGE_TYPES, token)
        except DeliverandoAPIError as exc:
            return _fail(str(exc))

        for shipper in shippers:
            shipper["label"] = f"{shipper.get('companyShortName')}|{shipper.get('name')}"
        if request.shipper.isdigit():
            shipper = next(
                (s for s in shippers if str(s.get("id")) == request.shipper), None
            )
            candidates: list[dict[str, Any]] = []
        else:
            shipper, candidates = _match(
                shippers, request.shipper, ("name", "companyShortName", "label")
            )
        if shipper is None:
            return _not_resolved("shipper", request.shipper, candidates, shippers, "label")

        state, candidates = _match(states, request.state, ("state",))
        if state is None:
            return _not_resolved("state", request.state, candidates, states, "state")
        try:
            zones = await self._list(
                EndpointName.ZONES, token, {"stateId": state.get("stateId")}
            )
        except DeliverandoAPIError as exc:
            return _fail(str(exc))
        # Deliverando's look-up/zones returns {"id", "zoneName", "stateId"}.
        zone, candidates = _match(zones, request.zone, ("zoneName", "zone"))
        if zone is None:
            return _not_resolved("zone", request.zone, candidates, zones, "zoneName")

        if request.package_type.isdigit():
            package = next(
                (p for p in package_types if str(p.get("id")) == request.package_type),
                None,
            )
            candidates = []
        else:
            package, candidates = _match(
                package_types, request.package_type, ("shipmentType",)
            )
        if package is None:
            return _not_resolved(
                "package type", request.package_type, candidates, package_types,
                "shipmentType",
            )
        package_id = package.get("id")
        custom = package_id == CUSTOM_PACKAGE_TYPE_ID
        if custom and request.custom_weight_kg is None:
            return _fail("The Custom package type needs custom_weight_kg; ask the user.")
        try:
            details = (
                await self._api.get(EndpointName.PACKAGE_TYPE, token, {"id": package_id})
            ).data
        except DeliverandoAPIError as exc:
            return _fail(str(exc))
        details = details if isinstance(details, dict) else {}

        def times(name: str) -> float | None:
            value = details.get(name)
            if isinstance(value, (int, float)):
                return value * request.number_of_packages
            return None

        if shipper.get("address") and request.address == shipper.get("address"):
            return _fail(
                "The delivery address is the shipper's pick-up address; "
                "they must be different."
            )

        payload = _empty_shipment()
        payload.update(
            {
                "shipperId": shipper.get("id"),
                "entityId": shipper.get("entityId") or "",
                "customerOrder": request.customer_order,
                "customerRef1": request.customer_ref1 or "",
                "customerRef2": request.customer_ref2 or "",
                "recpName": request.recipient_first_name,
                "recpLastName": request.recipient_last_name,
                "recpCompanyName": request.recipient_company or "",
                "recpNotificationEmail": request.recipient_email or "",
                "recpNotificationPhone": request.recipient_phone,
                "emailFlag": "1" if request.notify_by_email else "0",
                "phoneFlag": "1" if request.notify_by_phone else "0",
                "address": request.address,
                "addressAdditionalLine": request.address_line_2 or "",
                "addressCity": request.city or "",
                "addressZipCode": request.zip_code or "",
                "stateId": state.get("stateId"),
                "stateZoneId": zone.get("id"),
                "splDeliveryInstructions": request.delivery_instructions or "",
                "numberOfPackages": request.number_of_packages,
                "packageType": package_id,
                # As on the web page: the package type id doubles as the
                # weight band, unless the type is Custom.
                "weight": request.custom_weight_kg if custom else package_id,
                "customWeight": request.custom_weight_kg if custom else None,
                "cost": times("cost"),
                "volume": times("volume"),
                "deliverDate": _calendar_date(request.pickup_date),
                "deliveryStartTime": request.delivery_start_time or "",
                "deliveryEndTime": request.delivery_end_time or "",
                "shipmentType": request.shipment_type,
                "deliverAttempts": "1",
                "status": "1",
            }
        )
        summary = {
            "shipper": shipper["label"],
            "customerOrder": request.customer_order,
            "recipient": f"{request.recipient_first_name} {request.recipient_last_name}",
            "recipientCompany": request.recipient_company,
            "phone": request.recipient_phone,
            "email": request.recipient_email,
            "address": ", ".join(
                p for p in (request.address, request.address_line_2, request.city)
                if p
            ),
            "zone": zone.get("zoneName") or zone.get("zone"),
            "state": state.get("state"),
            "zipCode": request.zip_code,
            "packages": f"{request.number_of_packages} x {package.get('shipmentType')}",
            "customWeightKg": request.custom_weight_kg if custom else None,
            "pickupDate": payload["deliverDate"],
            "deliveryWindow": (
                f"{request.delivery_start_time}-{request.delivery_end_time}"
                if request.delivery_start_time else None
            ),
            "shipmentType": request.shipment_type,
            "customerRef1": request.customer_ref1,
            "customerRef2": request.customer_ref2,
            "instructions": request.delivery_instructions,
            "notifyByEmail": request.notify_by_email,
            "notifyByPhone": request.notify_by_phone,
            "cost": payload["cost"],
        }
        summary = {k: v for k, v in summary.items() if v not in (None, "")}
        return self._store(SHIPMENT_CREATE, payload, summary, context)

    async def _send_shipment(
        self, payload: dict[str, Any], token: str
    ) -> dict[str, Any]:
        payload = dict(payload)
        payload["createdDate"] = _gmt_now()
        geocode = await self._api.search(
            EndpointName.GEOCODE_ADDRESS, token,
            {"address": payload["address"], "zoneId": payload["stateZoneId"]},
        )
        result = geocode.data if isinstance(geocode.data, dict) else {}
        if result.get("status") == GEOCODE_PARTIAL:
            return _fail(
                "Deliverando could only partly verify the delivery address, so the "
                "shipment was not created. Ask the user to check the street, "
                "number and zone, then prepare it again."
            )
        if result.get("status") == GEOCODE_OK:
            payload["geocodingId"] = result.get("geocodingId")
            payload["activationDate"] = _gmt_now()
        await self._api.write(EndpointName.SHIPMENT_CREATE, token, json=payload)

        data: dict[str, Any] = {
            "customerOrder": payload["customerOrder"],
            "activated": payload["activationDate"] != "",
        }
        shipment_id = await self._find_created(payload["customerOrder"], token)
        if shipment_id is not None:
            data["shipmentId"] = shipment_id
        return {"ok": True, "data": data}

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
        try:
            if action.kind == STATUS_UPDATE:
                return await self._send_status_update(action.payload, context.access_token)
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


def create_shipment_action_tools(api: DeliverandoAPIService) -> list[BaseTool]:
    """Write tools for the configured write endpoints; none if none configured."""
    settings = api.settings
    actions = ShipmentActionTools(api)
    tools: list[BaseTool] = []

    @tool(args_schema=StatusUpdateInput)
    async def prepare_shipment_status_update(
        runtime: ToolRuntime[AgentRuntimeContext], **fields: Any
    ) -> dict[str, Any]:
        """Prepare a status change for one shipment and return a summary to confirm.

        Nothing is changed until the user confirms and confirm_shipment_action runs.
        """
        return await actions.prepare_status_update(
            StatusUpdateInput(**fields), runtime.context
        )

    @tool(args_schema=CreateShipmentInput)
    async def prepare_shipment_creation(
        runtime: ToolRuntime[AgentRuntimeContext], **fields: Any
    ) -> dict[str, Any]:
        """Prepare a new shipment and return a summary to confirm.

        Nothing is created until the user confirms and confirm_shipment_action runs.
        """
        return await actions.prepare_shipment_creation(
            CreateShipmentInput(**fields), runtime.context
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
    if tools:
        tools.append(confirm_shipment_action)
    return tools
