from datetime import date, timedelta
import json
from typing import Any

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.agent.context import AgentRuntimeContext
from app.agent.graph import ShipmentAgent
from app.agent.pending_actions import PendingActionStore
from app.config import Settings
from app.services.deliverando_api import DeliverandoAPIService, EndpointName
from app.tools.shipment_actions import (
    CreateShipmentInput,
    ShipmentActionTools,
    StatusUpdateInput,
    create_shipment_action_tools,
)

STATUSES = [
    {"id": 1, "enUS": "Created", "esCL": "Creado", "code": "CR"},
    {"id": 6, "enUS": "Delivered", "esCL": "Entregado", "code": "DL"},
    {"id": 7, "enUS": "Failed", "esCL": "Fallido", "code": "FL"},
    {"id": 11, "enUS": "Hidden", "esCL": "Oculto", "code": "HD"},
]
FAILED_CODES = [
    {"id": 1, "locale": "en_US", "reasonCode": "F01", "description": "Nobody home"},
    {"id": 2, "locale": "en_US", "reasonCode": "F02", "description": "Wrong address"},
]
SHIPPERS = [
    {"id": 42, "name": "Main Store", "companyShortName": "ACME",
     "entityId": "E-1", "address": "Warehouse 1"},
    {"id": 43, "name": "Outlet", "companyShortName": "ACME",
     "entityId": "E-1", "address": "Warehouse 2"},
]
STATES = [{"stateId": 13, "state": "Metropolitana"}, {"stateId": 5, "state": "Valparaiso"}]
ZONES = [
    {"id": 301, "zoneName": "Providencia", "stateId": 13},
    {"id": 302, "zoneName": "Las Condes", "stateId": 13},
    {"id": 303, "zoneName": "Peñalolén", "stateId": 13},
]
PACKAGE_TYPES = [{"id": 4, "shipmentType": "Small"}, {"id": 5, "shipmentType": "Custom"}]


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "anthropic_api_key": "test-key",
        "claude_model": "test-model",
        "deliverando_api_url": "https://api.qa2.deliverando.cl",
        "angular_origin": "http://localhost:4200",
        "shipment_details_path": "/details",
        "shipment_list_path": "/shipments",
        "shipment_tracking_path": "/tracking",
        "shipment_status_options_path": "/statuses",
        "shipment_id_param": "id",
        "shipment_create_path": "/save",
        "shipment_status_update_path": "/status-update",
        "update_status_options_path": "/update-statuses",
        "cancel_codes_path": "/cancel-codes",
        "failed_codes_path": "/failed-codes",
        "shippers_path": "/shippers",
        "states_path": "/states",
        "zones_path": "/zones",
        "package_types_path": "/package-types",
        "package_type_path": "/package-type",
        "geocode_path": "/geocode",
    }
    values.update(overrides)
    return Settings(**values)


class FakeDeliverando:
    """Answers the lookups and records every request."""

    def __init__(self, geocode_status: str = "OK", save_status: int = 200) -> None:
        self.requests: list[httpx.Request] = []
        self.geocode_status = geocode_status
        self.save_status = save_status

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/details":
            return httpx.Response(
                200, json={"shipmentId": 734407, "status": 1, "statuslabel": "Created"}
            )
        if path == "/update-statuses":
            return httpx.Response(200, json=STATUSES)
        if path == "/failed-codes":
            return httpx.Response(200, json=FAILED_CODES)
        if path == "/cancel-codes":
            return httpx.Response(200, json=[])
        if path == "/status-update":
            return httpx.Response(200, json={"message": "Status updated successfully"})
        if path == "/shippers":
            return httpx.Response(200, json=SHIPPERS)
        if path == "/states":
            return httpx.Response(200, json=STATES)
        if path == "/zones":
            assert request.url.params["stateId"] == "13"
            return httpx.Response(200, json=ZONES)
        if path == "/package-types":
            return httpx.Response(200, json=PACKAGE_TYPES)
        if path == "/package-type":
            return httpx.Response(200, json={"cost": 2500, "weight": 2, "volume": 3})
        if path == "/geocode":
            return httpx.Response(
                200, json={"status": self.geocode_status, "geocodingId": 999}
            )
        if path == "/save":
            if self.save_status != 200:
                return httpx.Response(
                    self.save_status, json={"details": "Customer order already exists"}
                )
            return httpx.Response(200)
        if path == "/shipments":
            return httpx.Response(
                200, json={"totalCount": 1, "shipments": [{"shipmentId": 900001}]}
            )
        return httpx.Response(404)

    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]


def context(api: DeliverandoAPIService, store: PendingActionStore, turn: str) -> AgentRuntimeContext:
    return AgentRuntimeContext(
        "user-token", api, thread_id="thread-1", turn_id=turn, pending_actions=store
    )


def create_request(**overrides: Any) -> CreateShipmentInput:
    values: dict[str, Any] = {
        "shipper": "main store",
        "customer_order": "PO-77",
        "recipient_first_name": "Ana",
        "recipient_last_name": "Rojas",
        "recipient_phone": "+56 9 1234 5678",
        "state": "metropolitana",
        "zone": "providencia",
        "address": "Av. Providencia 1234",
        "package_type": "Small",
        "number_of_packages": 2,
        "pickup_date": date.today() + timedelta(days=1),
        "delivery_start_time": "10",
    }
    values.update(overrides)
    return CreateShipmentInput(**values)


async def open_api(fake: FakeDeliverando) -> DeliverandoAPIService:
    api = DeliverandoAPIService(make_settings(), httpx.MockTransport(fake))
    await api.open()
    return api


@pytest.mark.asyncio
async def test_status_update_needs_confirmation_in_a_later_turn() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    store = PendingActionStore()
    tools = ShipmentActionTools(api)
    try:
        prepared = await tools.prepare_status_update(
            StatusUpdateInput(
                shipment_id="734407", status="failed", reason="nobody home",
                description="Rang twice",
            ),
            context(api, store, "turn-1"),
        )
        assert prepared["ok"] is True
        assert prepared["summary"]["newStatus"] == "Failed"
        assert prepared["summary"]["reason"] == "Nobody home"
        assert "/status-update" not in fake.paths()

        same_turn = await tools.confirm(
            prepared["confirmation_id"], context(api, store, "turn-1")
        )
        assert same_turn["ok"] is False
        assert "/status-update" not in fake.paths()

        done = await tools.confirm(
            prepared["confirmation_id"], context(api, store, "turn-2")
        )
        again = await tools.confirm(
            prepared["confirmation_id"], context(api, store, "turn-3")
        )
    finally:
        await api.close()

    assert done == {
        "ok": True,
        "data": {"shipmentId": 734407, "message": "Status updated successfully"},
    }
    assert again["ok"] is False
    sent = [r for r in fake.requests if r.url.path == "/status-update"]
    assert len(sent) == 1
    assert sent[0].method == "POST"
    assert sent[0].headers["Authorization"] == "Bearer user-token"
    assert sent[0].headers["Content-Type"].startswith("multipart/form-data")
    body = sent[0].content.decode()
    assert 'name="payload"' in body and "application/json" in body
    payload = json.loads(body.split("\r\n\r\n", 1)[1].rsplit("\r\n--", 1)[0])
    assert payload["shipmentId"] == 734407
    assert payload["status"] == 7
    assert payload["reasonCode"] == "F01"
    assert payload["description"] == "Rang twice"
    assert payload["selectedTripId"] is None


@pytest.mark.asyncio
async def test_confirmation_is_scoped_to_the_conversation() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    store = PendingActionStore()
    tools = ShipmentActionTools(api)
    try:
        prepared = await tools.prepare_status_update(
            StatusUpdateInput(shipment_id="734407", status="Delivered"),
            context(api, store, "turn-1"),
        )
        other = AgentRuntimeContext(
            "user-token", api, thread_id="thread-2", turn_id="turn-2",
            pending_actions=store,
        )
        result = await tools.confirm(prepared["confirmation_id"], other)
    finally:
        await api.close()
    assert result["ok"] is False
    assert "/status-update" not in fake.paths()


@pytest.mark.asyncio
async def test_unknown_or_hidden_status_lists_the_options() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    tools = ShipmentActionTools(api)
    try:
        result = await tools.prepare_status_update(
            StatusUpdateInput(shipment_id="734407", status="Hidden"),
            context(api, PendingActionStore(), "turn-1"),
        )
    finally:
        await api.close()
    assert result["ok"] is False
    assert result["available"] == ["Created", "Delivered", "Failed"]


@pytest.mark.asyncio
async def test_unmatched_reason_is_kept_as_description_not_an_error() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    tools = ShipmentActionTools(api)
    try:
        result = await tools.prepare_status_update(
            StatusUpdateInput(
                shipment_id="734407", status="Delivered",
                reason="Left with the concierge",
            ),
            context(api, PendingActionStore(), "turn-1"),
        )
    finally:
        await api.close()
    assert result["ok"] is True
    assert result["summary"]["newStatus"] == "Delivered"
    assert result["summary"]["description"] == "Left with the concierge"
    assert "reason" not in result["summary"]


@pytest.mark.asyncio
async def test_create_shipment_sends_the_web_app_payload_after_confirmation() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    store = PendingActionStore()
    tools = ShipmentActionTools(api)
    try:
        prepared = await tools.prepare_shipment_creation(
            create_request(), context(api, store, "turn-1")
        )
        assert prepared["ok"] is True, prepared
        assert "/save" not in fake.paths()
        assert "/geocode" not in fake.paths()
        assert prepared["summary"]["shipper"] == "ACME|Main Store"
        assert prepared["summary"]["deliveryWindow"] == "10:00-21:00"

        done = await tools.confirm(
            prepared["confirmation_id"], context(api, store, "turn-2")
        )
    finally:
        await api.close()

    assert done == {
        "ok": True,
        "data": {"customerOrder": "PO-77", "activated": True, "shipmentId": 900001},
    }
    geocode = next(r for r in fake.requests if r.url.path == "/geocode")
    assert json.loads(geocode.content) == {
        "address": "Av. Providencia 1234", "zoneId": 301,
    }
    save = next(r for r in fake.requests if r.url.path == "/save")
    payload = json.loads(save.content)
    assert payload["shipperId"] == 42
    assert payload["entityId"] == "E-1"
    assert payload["stateId"] == 13
    assert payload["stateZoneId"] == 301
    assert payload["packageType"] == 4
    assert payload["weight"] == 4
    assert payload["cost"] == 5000
    assert payload["numberOfPackages"] == 2
    assert payload["recpNotificationPhone"] == "+56912345678"
    assert payload["geocodingId"] == 999
    assert payload["status"] == "1"
    assert payload["deliverAttempts"] == "1"
    assert payload["deliveryStartTime"] == "10:00"
    assert payload["deliveryEndTime"] == "21:00"
    assert payload["activationDate"] and payload["createdDate"]


@pytest.mark.asyncio
async def test_zone_matches_zone_name_ignoring_case_and_accents() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    tools = ShipmentActionTools(api)
    try:
        ctx = context(api, PendingActionStore(), "turn-1")
        accented = await tools.prepare_shipment_creation(
            create_request(zone="penalolen"), ctx
        )
        unknown = await tools.prepare_shipment_creation(
            create_request(zone="La Florida"), ctx
        )
    finally:
        await api.close()

    assert accented["ok"] is True
    assert accented["summary"]["zone"] == "Peñalolén"
    assert unknown["ok"] is False
    assert "Providencia" in unknown["available"]


@pytest.mark.asyncio
async def test_partially_geocoded_address_is_not_saved() -> None:
    fake = FakeDeliverando(geocode_status="PARTIALLY_NORMALIZED")
    api = await open_api(fake)
    store = PendingActionStore()
    tools = ShipmentActionTools(api)
    try:
        prepared = await tools.prepare_shipment_creation(
            create_request(), context(api, store, "turn-1")
        )
        result = await tools.confirm(
            prepared["confirmation_id"], context(api, store, "turn-2")
        )
    finally:
        await api.close()
    assert result["ok"] is False
    assert "/save" not in fake.paths()


@pytest.mark.asyncio
async def test_rejected_save_reports_deliverando_reason() -> None:
    fake = FakeDeliverando(save_status=400)
    api = await open_api(fake)
    store = PendingActionStore()
    tools = ShipmentActionTools(api)
    try:
        prepared = await tools.prepare_shipment_creation(
            create_request(), context(api, store, "turn-1")
        )
        result = await tools.confirm(
            prepared["confirmation_id"], context(api, store, "turn-2")
        )
    finally:
        await api.close()
    assert result["ok"] is False
    assert "Customer order already exists" in result["error"]


@pytest.mark.asyncio
async def test_ambiguous_shipper_and_custom_weight_are_asked_for() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    tools = ShipmentActionTools(api)
    ctx = context(api, PendingActionStore(), "turn-1")
    try:
        ambiguous = await tools.prepare_shipment_creation(
            create_request(shipper="ACME"), ctx
        )
        custom = await tools.prepare_shipment_creation(
            create_request(package_type="custom"), ctx
        )
    finally:
        await api.close()
    assert ambiguous["ok"] is False
    assert ambiguous["candidates"] == ["ACME|Main Store", "ACME|Outlet"]
    assert custom["ok"] is False and "custom_weight_kg" in custom["error"]


def test_create_input_validation() -> None:
    with pytest.raises(ValueError, match="past"):
        create_request(pickup_date=date.today() - timedelta(days=1))
    with pytest.raises(ValueError, match="phone"):
        create_request(recipient_phone="12345")
    with pytest.raises(ValueError, match="5 hours"):
        create_request(delivery_start_time="14:00", delivery_end_time="16:00")


def test_write_tools_only_exist_when_configured() -> None:
    read_only = make_settings(shipment_create_path=None, shipment_status_update_path=None)
    assert create_shipment_action_tools(DeliverandoAPIService(read_only)) == []
    names = {
        t.name for t in create_shipment_action_tools(DeliverandoAPIService(make_settings()))
    }
    assert names == {
        "prepare_shipment_status_update",
        "prepare_shipment_creation",
        "prepare_shipments_from_upload",
        "get_field_options",
        "confirm_shipment_action",
    }
    for t in create_shipment_action_tools(DeliverandoAPIService(make_settings())):
        properties = t.args_schema.model_json_schema().get("properties", {})
        assert "runtime" not in properties and "access_token" not in properties


@pytest.mark.asyncio
async def test_write_is_refused_for_other_endpoints() -> None:
    api = DeliverandoAPIService(make_settings())
    with pytest.raises(ValueError):
        await api.write(EndpointName.SHIPMENT_LIST, "token", json={})


class ToolCallingFakeModel(GenericFakeChatModel):
    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any) -> Any:
        return self


def tool_call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


@pytest.mark.asyncio
async def test_agent_cannot_prepare_and_confirm_in_one_reply() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    def confirm_call() -> AIMessage:
        # The confirmation id is random; read the one the agent stored.
        confirmation_id = next(iter(agent._pending_actions._actions))
        return tool_call(
            "confirm_shipment_action", {"confirmation_id": confirmation_id}, "c"
        )

    def replies() -> Any:
        # Turn 1: prepare, then (wrongly) try to confirm straight away.
        yield tool_call(
            "prepare_shipment_status_update",
            {"shipment_id": "734407", "status": "Delivered"},
            "p1",
        )
        yield confirm_call()
        yield AIMessage(content="Shall I mark 734407 as Delivered?")
        # Turn 2: the user answered yes.
        yield confirm_call()
        yield AIMessage(content="Done: 734407 is now Delivered.")

    try:
        agent = ShipmentAgent(
            make_settings(), api, model=ToolCallingFakeModel(messages=replies())
        )
        first = await agent.invoke("Mark 734407 delivered, it was handed over", "conv-1", "secret")
        assert "/status-update" not in fake.paths()
        assert agent.awaits_confirmation("conv-1", "secret")
        assert not agent.awaits_confirmation("conv-1", "other-user")
        second = await agent.invoke("yes, that is right", "conv-1", "secret")
        assert not agent.awaits_confirmation("conv-1", "secret")
    finally:
        await api.close()

    assert first == "Shall I mark 734407 as Delivered?"
    assert second == "Done: 734407 is now Delivered."
    assert fake.paths().count("/status-update") == 1
