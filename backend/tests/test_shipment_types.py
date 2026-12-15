"""Shipment types: each one sends the request the web app's create page sends.

See `buildShipmentPayload`, `buildTransferPayload` and `buildReversePayload`
in the web app's `shipment.component.ts`.
"""

from datetime import date, timedelta
import json
from typing import Any

import httpx
import pytest

from app.agent.context import AgentRuntimeContext
from app.agent.pending_actions import PendingActionStore
from app.agent.uploads import UploadStore
from app.services.deliverando_api import DeliverandoAPIService
from app.services.shipment_sheet import read_shipment_sheet
from app.tools.shipment_actions import (
    CreateShipmentInput,
    ShipmentActionTools,
    UploadedShipmentsInput,
)
from tests.test_shipment_actions import FakeDeliverando, make_settings
from tests.test_shipment_upload import xlsx

TOMORROW = date.today() + timedelta(days=1)
ENABLED_TYPES = [
    {"shipmentTypeId": 1, "code": "STANDARD", "name": "Standard", "enabled": True},
    {"shipmentTypeId": 2, "code": "TRANSFER", "name": "Transfer", "enabled": True},
    {"shipmentTypeId": 3, "code": "SPOT", "name": "Spot", "enabled": True},
    {"shipmentTypeId": 4, "code": "REVERSE", "name": "Reverse", "enabled": True},
]
STORE = {
    "id": 42, "name": "Main Store", "companyShortName": "ACME", "entityId": "E-1",
    "address": "Warehouse 1", "addressZone": "Las Condes", "addressState": "Metropolitana",
    "addressCity": "Santiago", "stateId": 13, "stateZoneId": 302, "zoneId": 302,
    "geocodingId": 4242, "recpName": "Carla", "recpLastName": "Soto",
    "recpNotificationEmail": "store@acme.cl", "recpNotificationPhone": "+56922223333",
    "specialPickUpInstructions": "Dock 3",
}
OUTLET = {
    "id": 43, "name": "Outlet", "companyShortName": "ACME", "entityId": "E-1",
    "address": "Warehouse 2", "addressZone": "Providencia", "addressState": "Metropolitana",
    "stateId": 13, "stateZoneId": 301, "zoneId": 301, "geocodingId": 4343,
    "recpName": "Luis", "recpLastName": "Vera", "recpNotificationPhone": "+56933334444",
}


class TypedDeliverando(FakeDeliverando):
    """Adds the shipment-type endpoints; records which shippers were asked for."""

    def __init__(self, types: list[dict[str, Any]] = ENABLED_TYPES,
                 max_packages: int | None = None) -> None:
        super().__init__()
        self.types = types
        self.max_packages = max_packages

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/shipment-types":
            self.requests.append(request)
            return httpx.Response(200, json=self.types)
        if path == "/shippers-by-type":
            self.requests.append(request)
            return httpx.Response(200, json=[STORE, OUTLET])
        if path == "/operational-params":
            self.requests.append(request)
            params = []
            if self.max_packages is not None:
                params.append({"paramName": "MAX_NUMBER_OF_PACKAGES",
                               "paramValue": str(self.max_packages)})
            return httpx.Response(200, json=params)
        return super().__call__(request)

    def saved(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests if r.url.path == "/save"]

    def geocoded(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests if r.url.path == "/geocode"]


TYPED_PATHS = {
    "shipment_types_path": "/shipment-types",
    "shippers_by_type_path": "/shippers-by-type",
    "operational_params_path": "/operational-params",
}


class Harness:
    def __init__(self, fake: TypedDeliverando | None = None, **settings: Any) -> None:
        self.fake = fake or TypedDeliverando()
        overrides = {**TYPED_PATHS, **settings}
        self.api = DeliverandoAPIService(
            make_settings(**overrides), httpx.MockTransport(self.fake)
        )
        self.store = PendingActionStore()
        self.uploads = UploadStore()
        self.tools = ShipmentActionTools(self.api)

    def context(self, turn: str) -> AgentRuntimeContext:
        return AgentRuntimeContext(
            "user-token", self.api, thread_id="thread-1", turn_id=turn,
            pending_actions=self.store, uploads=self.uploads,
        )

    async def create(self, request: CreateShipmentInput) -> tuple[dict, dict]:
        """Prepare, then confirm in a later turn."""
        await self.api.open()
        try:
            prepared = await self.tools.prepare_shipment_creation(
                request, self.context("turn-1")
            )
            assert prepared["ok"] is True, prepared
            done = await self.tools.confirm(
                prepared["confirmation_id"], self.context("turn-2")
            )
        finally:
            await self.api.close()
        return prepared, done

    async def prepare_only(self, request: CreateShipmentInput) -> dict:
        await self.api.open()
        try:
            return await self.tools.prepare_shipment_creation(
                request, self.context("turn-1")
            )
        finally:
            await self.api.close()


BASE = {"customer_order": "PO-1", "package_type": "Small", "number_of_packages": 2,
        "pickup_date": TOMORROW}
RECIPIENT = {"recipient_first_name": "Ana", "recipient_last_name": "Rojas",
             "recipient_phone": "+56912345678", "state": "Metropolitana",
             "zone": "Providencia", "address": "Av. Providencia 1234"}
SENDER = {"sender_first_name": "Pedro", "sender_last_name": "Diaz",
          "sender_phone": "+56977778888", "sender_email": "pedro@mail.cl",
          "origin_state": "Metropolitana", "origin_zone": "Peñalolén",
          "origin_address": "Los Presidentes 55", "origin_instructions": "Ring twice"}


def request(**values: Any) -> CreateShipmentInput:
    return CreateShipmentInput(**{**BASE, **values})


# --------------------------------------------------------------------------- #
# One request shape per type
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_standard_goes_from_a_shipper_to_an_entered_address() -> None:
    harness = Harness()
    prepared, done = await harness.create(
        request(shipper="Main Store", delivery_start_time="10", **RECIPIENT)
    )

    assert done["ok"] is True and done["data"]["activated"] is True
    [payload] = harness.fake.saved()
    assert payload["shipmentType"] == "Standard" and payload["shipmentTypeId"] == 1
    assert payload["shipperId"] == 42 and payload["entityId"] == "E-1"
    assert payload["recpName"] == "Ana" and payload["address"] == "Av. Providencia 1234"
    assert (payload["stateId"], payload["stateZoneId"]) == (13, 301)
    assert (payload["addressState"], payload["addressZone"]) == ("Metropolitana", "Providencia")
    assert (payload["deliveryStartTime"], payload["deliveryEndTime"]) == ("10:00", "21:00")
    assert payload["geocodingId"] == 999
    assert payload["senderEmailFlag"] == "1"
    assert "originSender" not in payload and "destinationShipperId" not in payload
    assert harness.fake.geocoded() == [{"address": "Av. Providencia 1234", "zoneId": 301}]
    by_type = [r for r in harness.fake.requests if r.url.path == "/shippers-by-type"]
    assert [r.url.params["shipmentTypeId"] for r in by_type] == ["1"]
    assert prepared["summary"]["shipmentType"] == "Standard"


@pytest.mark.asyncio
async def test_transfer_delivers_to_the_destination_shipper() -> None:
    harness = Harness()
    prepared, done = await harness.create(
        request(shipment_type="Transfer", shipper="Main Store",
                destination_shipper="Outlet")
    )

    assert done["ok"] is True and done["data"]["activated"] is True
    [payload] = harness.fake.saved()
    assert payload["shipmentType"] == "Transfer" and payload["shipmentTypeId"] == 2
    assert payload["shipperId"] == 42 and payload["destinationShipperId"] == 43
    # Recipient and address are the destination shipper's (setConsignee).
    assert (payload["recpName"], payload["recpLastName"]) == ("Luis", "Vera")
    assert payload["recpCompanyName"] == "ACME"
    assert payload["recpNotificationPhone"] == "+56933334444"
    assert payload["address"] == "Warehouse 2"
    assert (payload["stateId"], payload["stateZoneId"]) == (13, 301)
    assert payload["geocodingId"] == 4343
    assert payload["splDeliveryInstructions"] == ""
    assert payload["deliveryStartTime"] is None and payload["deliveryEndTime"] is None
    assert "originSender" not in payload
    # Both ends are shippers with known coordinates: nothing to geocode.
    assert harness.fake.geocoded() == []
    assert prepared["summary"]["destinationShipper"] == "ACME|Outlet"


@pytest.mark.asyncio
async def test_spot_goes_between_two_entered_addresses_without_a_shipper() -> None:
    harness = Harness()
    prepared, done = await harness.create(
        request(shipment_type="spot", **SENDER, **RECIPIENT)
    )

    assert done["ok"] is True and done["data"]["activated"] is True
    [payload] = harness.fake.saved()
    assert payload["shipmentType"] == "Spot" and payload["shipmentTypeId"] == 3
    assert "shipperId" not in payload
    assert payload["entityId"] == "E-1"
    assert payload["address"] == "Av. Providencia 1234"
    assert payload["stateZoneId"] == 301
    origin = payload["originSender"]
    assert origin["senderFirstName"] == "Pedro" and origin["senderPhone"] == "+56977778888"
    assert (origin["originStateId"], origin["originZoneId"]) == (13, 303)
    assert origin["originAddress"] == "Los Presidentes 55"
    assert origin["originDeliveryInstructions"] == "Ring twice"
    assert origin["originGeocodingId"] == 999
    assert payload["senderEmailFlag"] == "1" and payload["senderPhoneFlag"] == "1"
    assert harness.fake.geocoded() == [
        {"address": "Av. Providencia 1234", "zoneId": 301},
        {"address": "Los Presidentes 55", "zoneId": 303},
    ]
    # Spot has no per-shipper package limit.
    assert "/operational-params" not in harness.fake.paths()
    assert "Pedro" in prepared["summary"]["sender"]


@pytest.mark.asyncio
async def test_reverse_picks_up_at_an_address_and_returns_to_a_shipper() -> None:
    harness = Harness()
    prepared, done = await harness.create(
        request(shipment_type="Devolución", destination_shipper="Main Store", **SENDER)
    )

    assert done["ok"] is True and done["data"]["activated"] is True
    [payload] = harness.fake.saved()
    assert payload["shipmentType"] == "Reverse" and payload["shipmentTypeId"] == 4
    assert payload["shipperId"] == 42 and payload["shipperName"] == "Main Store"
    assert "destinationShipperId" not in payload
    assert payload["address"] == "Warehouse 1"
    assert (payload["recpName"], payload["recpCompanyName"]) == ("Carla", "ACME")
    # buildReversePayload takes the state and zone ids from the origin.
    assert (payload["stateId"], payload["stateZoneId"]) == (13, 303)
    assert payload["geocodingId"] == 4242
    assert payload["splDeliveryInstructions"] == "Dock 3"
    assert payload["originSender"]["originGeocodingId"] == 999
    # Only the entered (origin) address is geocoded.
    assert harness.fake.geocoded() == [{"address": "Los Presidentes 55", "zoneId": 303}]
    assert prepared["summary"]["pickupAddress"].startswith("Los Presidentes 55")


# --------------------------------------------------------------------------- #
# Validation per type
# --------------------------------------------------------------------------- #


def test_each_type_asks_for_its_own_fields() -> None:
    with pytest.raises(ValueError, match="A Standard shipment needs: Shipper, Recipient"):
        request()
    with pytest.raises(ValueError, match="A Transfer shipment needs: Destination shipper"):
        request(shipment_type="Transfer", shipper="Main Store")
    with pytest.raises(ValueError, match="A Spot shipment needs: Sender first name"):
        request(shipment_type="Spot", **RECIPIENT)
    with pytest.raises(ValueError, match="A Reverse shipment needs: Sender first name"):
        request(shipment_type="Reverse", destination_shipper="Outlet")
    # Fields a type does not use are not asked for.
    assert request(shipment_type="Transfer", shipper="A", destination_shipper="B")


def test_type_names_and_window_rules() -> None:
    assert request(shipper="A", **RECIPIENT).shipment_type == "STANDARD"
    assert request(shipment_type="delivery", shipper="A", **RECIPIENT).shipment_type == "STANDARD"
    assert request(shipment_type="Estándar", shipper="A", **RECIPIENT).shipment_type == "STANDARD"
    assert request(shipment_type="transferencia", shipper="A",
                   destination_shipper="B").shipment_type == "TRANSFER"
    assert request(shipment_type="4", destination_shipper="B",
                   **SENDER).shipment_type == "REVERSE"
    with pytest.raises(ValueError, match="not a shipment type"):
        request(shipment_type="Express", shipper="A", **RECIPIENT)
    with pytest.raises(ValueError, match="only be set for Standard"):
        request(shipment_type="Spot", delivery_start_time="10", **SENDER, **RECIPIENT)
    with pytest.raises(ValueError, match="phone"):
        request(shipment_type="Spot", **{**SENDER, "sender_phone": "123"}, **RECIPIENT)


@pytest.mark.asyncio
async def test_disabled_type_lists_the_enabled_ones() -> None:
    harness = Harness(TypedDeliverando(types=[
        ENABLED_TYPES[0], {**ENABLED_TYPES[2], "enabled": False}, ENABLED_TYPES[3],
    ]))
    result = await harness.prepare_only(request(shipment_type="Spot", **SENDER, **RECIPIENT))
    assert result["ok"] is False
    assert "Spot shipments are not enabled" in result["error"]
    assert result["available"] == ["Standard", "Reverse"]


@pytest.mark.asyncio
async def test_same_shipper_or_same_address_at_both_ends_is_refused() -> None:
    harness = Harness()
    same_shipper = await harness.prepare_only(
        request(shipment_type="Transfer", shipper="Main Store", destination_shipper="42")
    )
    same_address = await Harness().prepare_only(request(
        shipment_type="Spot",
        **{**SENDER, "origin_zone": "Providencia", "origin_address": "av. providencia 1234"},
        **RECIPIENT,
    ))
    assert same_shipper["ok"] is False and "must be different" in same_shipper["error"]
    assert same_address["ok"] is False and "same" in same_address["error"]


@pytest.mark.asyncio
async def test_shipper_package_limit_is_applied() -> None:
    harness = Harness(TypedDeliverando(max_packages=1))
    result = await harness.prepare_only(request(shipper="Main Store", **RECIPIENT))
    assert result["ok"] is False and "at most 1 packages" in result["error"]
    params = next(r for r in harness.fake.requests if r.url.path == "/operational-params")
    assert params.url.params["shipperId"] == "42"


@pytest.mark.asyncio
async def test_without_type_endpoints_the_web_app_ids_and_all_shippers_are_used() -> None:
    harness = Harness(
        shipment_types_path=None, shippers_by_type_path=None, operational_params_path=None
    )
    harness.fake.types = []
    _, done = await harness.create(
        request(shipment_type="Reverse", destination_shipper="Main Store", **SENDER)
    )
    assert done["ok"] is True
    [payload] = harness.fake.saved()
    assert payload["shipmentTypeId"] == 4 and payload["shipperId"] == 42
    paths = harness.fake.paths()
    assert "/shippers" in paths and "/shipment-types" not in paths


# --------------------------------------------------------------------------- #
# A spreadsheet mixing types
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_one_file_can_mix_shipment_types() -> None:
    headers = [
        "Tipo de envío", "Shipper", "Shipper destino", "Customer order",
        "Nombre remitente", "Apellido remitente", "Teléfono remitente",
        "Región origen", "Comuna origen", "Dirección origen",
        "Nombre", "Apellido", "Teléfono", "Región", "Comuna", "Dirección",
        "Package type", "Number of packages", "Pick-up date",
    ]
    sender = ["Pedro", "Diaz", 56977778888, "Metropolitana", "Peñalolén", "Los Presidentes 55"]
    recipient = ["Ana", "Rojas", "+56912345678", "Metropolitana", "Providencia", "Av. Italia 9"]
    none6 = [None] * 6
    tail = ["Small", 1, TOMORROW]
    sheet = read_shipment_sheet("mixed.xlsx", xlsx([
        headers,
        ["Estándar", "Main Store", None, "M1", *none6, *recipient, *tail],
        ["Transfer", "Main Store", "Outlet", "M2", *none6, *none6, *tail],
        ["Spot", None, None, "M3", *sender, *recipient, *tail],
        ["Reverse", None, "Outlet", "M4", *sender, *none6, *tail],
        ["Reverse", None, None, "M5", *sender, *none6, *tail],
    ]))
    assert sheet.ignored_columns == ()

    harness = Harness()
    harness.uploads.put("thread-1", sheet)
    await harness.api.open()
    try:
        prepared = await harness.tools.prepare_uploaded_shipments(
            UploadedShipmentsInput(), harness.context("turn-1")
        )
        done = await harness.tools.confirm(
            prepared["confirmation_id"], harness.context("turn-2")
        )
    finally:
        await harness.api.close()

    summary = prepared["summary"]
    assert (summary["ready"], summary["withProblems"]) == (4, 1)
    assert summary["problems"][0] == {
        "row": 6, "error": "A Reverse shipment needs: Destination shipper.",
    }
    assert [s["type"] for s in summary["shipments"]] == [
        "Standard", "Transfer", "Spot", "Reverse",
    ]
    assert done["ok"] is True and done["data"]["created"] == 4
    saved = {p["customerOrder"]: p for p in harness.fake.saved()}
    assert {o: p["shipmentTypeId"] for o, p in saved.items()} == {
        "M1": 1, "M2": 2, "M3": 3, "M4": 4,
    }
    assert saved["M3"]["originSender"]["senderPhone"] == "+56977778888"
    assert saved["M4"]["shipperId"] == 43
    # Shippers are fetched once per type, not once per row.
    by_type = [r.url.params["shipmentTypeId"]
               for r in harness.fake.requests if r.url.path == "/shippers-by-type"]
    assert sorted(by_type) == ["1", "2", "3", "4"]
