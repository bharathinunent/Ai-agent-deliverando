"""Shipment data shown as cards, tables and timelines (feedback #6)."""

from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest
from langchain_core.messages import AIMessage

from app.agent.display import (
    MAX_BLOCKS_PER_ANSWER,
    DisplayStore,
    history_block,
    page_block,
    read_block,
    result_block,
    review_block,
    shipment_block,
    shipments_block,
)
from app.agent.graph import ShipmentAgent
from app.main import create_app
from tests.test_shipment_actions import (
    FakeDeliverando,
    ToolCallingFakeModel,
    make_settings,
    open_api,
    tool_call,
)

DETAILS = {
    "shipmentId": 734407, "statuslabel": "Failed", "customerOrder": "PO-77",
    "recpName": "Ana", "recpLastName": "Rojas", "recpNotificationPhone": "+56912345678",
    "address": "Av. Providencia 1234", "addressAdditionalLine": "Depto 5",
    "addressZone": "Providencia", "addressState": "Metropolitana",
    "deliveryStartTime": "10:00", "deliveryEndTime": "15:00", "deliverAttempts": 2,
    "failedCodeDescription": "Nobody home", "recpCompanyName": "",
    "internalFlag": {"x": 1},
}


def test_shipment_card_keeps_useful_fields_in_order() -> None:
    block = shipment_block(DETAILS)
    assert block["kind"] == "shipment"
    assert (block["shipment_id"], block["status"]) == (734407, "Failed")
    assert block["fields"] == [
        {"key": "customerOrder", "value": "PO-77"},
        {"key": "recipient", "value": "Ana Rojas"},
        {"key": "phone", "value": "+56912345678"},
        {"key": "address", "value": "Av. Providencia 1234, Depto 5"},
        {"key": "zone", "value": "Providencia"},
        {"key": "state", "value": "Metropolitana"},
        {"key": "deliveryWindow", "value": "10:00-15:00"},
        {"key": "attempts", "value": 2},
        {"key": "failedReason", "value": "Nobody home"},
    ]


def test_list_table_uses_only_columns_with_data() -> None:
    block = shipments_block({
        "totalCount": 31,
        "shipments": [
            {"shipmentId": 1, "statusEn": "Created", "customerOrder": "A"},
            {"shipmentId": 2, "statusEn": "Delivered", "customerOrder": "B"},
        ],
    })
    assert block["columns"] == ["shipmentId", "status", "customerOrder"]
    assert block["rows"][1] == {"shipmentId": 2, "status": "Delivered", "customerOrder": "B"}
    assert block["total"] == 31


def test_history_becomes_a_timeline() -> None:
    block = history_block({
        "shipmentId": "734407",
        "events": [
            {"statusEn": "Created", "updatedDateString": "01 Dec 2026 10:00"},
            {"statusCl": "Fallido", "updatedDateString": "02 Dec 2026 12:00",
             "failedDescription": "Nobody home", "deliveryAttempts": 1},
        ],
    })
    assert [e["status"] for e in block["events"]] == ["Created", "Fallido"]
    assert block["events"][1]["fields"] == [
        {"key": "attempts", "value": 1}, {"key": "failedReason", "value": "Nobody home"}
    ]


def test_failed_reads_show_nothing() -> None:
    assert read_block("get_shipment_details", {"ok": False, "error": "x"}) is None
    assert read_block("get_field_options", {"ok": True, "data": {}}) is None


def test_bulk_review_and_result_have_tables_and_problems() -> None:
    review = review_block("create_shipments_from_upload", {
        "file": "f.xlsx", "rowsInFile": 3, "ready": 2, "withProblems": 1,
        "shipments": [{"row": 2, "type": "Standard", "customerOrder": "A"},
                      {"row": 3, "type": "Spot", "customerOrder": "B"}],
        "problems": [{"row": 4, "error": "Zone is missing"}],
    })
    assert review["columns"] == ["row", "type", "customerOrder"]
    assert review["problems"] == [{"row": 4, "error": "Zone is missing"}]
    result = result_block("create_shipments_from_upload", {"ok": True, "data": {
        "file": "f.xlsx", "created": 1, "failed": 1,
        "createdShipments": [{"row": 2, "shipmentId": 900001, "customerOrder": "A"}],
        "failedRows": [{"row": 3, "customerOrder": "B", "error": "refused"}],
    }})
    assert result is not None and result["ok"] is True
    assert result["rows"] == [{"row": 2, "shipmentId": 900001, "customerOrder": "A"}]
    assert result["problems"] == [{"row": 3, "error": "refused"}]


def test_store_keeps_the_latest_turn_one_review_and_a_few_blocks() -> None:
    store = DisplayStore()
    store.add("t", "turn-1", {"kind": "shipment"})
    store.add("t", "turn-2", {"kind": "review", "n": 1})
    store.add("t", "turn-2", {"kind": "review", "n": 2})
    assert store.get("t", "turn-1") == []
    assert store.get("t", "turn-2") == [{"kind": "review", "n": 2}]
    for _ in range(MAX_BLOCKS_PER_ANSWER + 2):
        store.add("t", "turn-2", {"kind": "shipment"})
    assert len(store.get("t", "turn-2")) == MAX_BLOCKS_PER_ANSWER


@pytest.mark.asyncio
async def test_agent_answers_carry_cards_for_reads_reviews_and_results() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)

    def replies() -> Any:
        yield tool_call("get_shipment_details", {"shipment_id": "734407"}, "d1")
        yield AIMessage(content="Shipment 734407 is Created.")
        yield tool_call(
            "prepare_shipment_status_update",
            {"shipment_id": "734407", "status": "Delivered"}, "p1",
        )
        yield AIMessage(content="Mark 734407 as Delivered?")
        yield AIMessage(content="Done.")

    try:
        agent = ShipmentAgent(
            make_settings(), api, model=ToolCallingFakeModel(messages=replies())
        )
        await agent.invoke("tell me everything about 734407", "c", "secret")
        read = agent.display_for("c", "secret")
        await agent.invoke("mark it delivered", "c", "secret")
        review = agent.display_for("c", "secret")
        await agent.invoke("Yes", "c", "secret", choice="confirm")
        done = agent.display_for("c", "secret")
    finally:
        await api.close()

    assert [b["kind"] for b in read] == ["shipment"]
    assert read[0]["shipment_id"] == 734407 and read[0]["status"] == "Created"
    assert [b["kind"] for b in review] == ["review"]
    assert {"key": "newStatus", "value": "Delivered"} in review[0]["fields"]
    assert [b["kind"] for b in done] == ["result"]
    assert {"key": "shipmentId", "value": 734407} in done[0]["fields"]
    assert agent.display_for("c", "someone-else") == []


def test_chat_response_includes_display_only_when_there_is_some() -> None:
    app = create_app(
        make_settings(),
        deliverando_transport=httpx.MockTransport(lambda _: httpx.Response(204)),
    )
    with TestClient(app) as client:

        async def fake_invoke(*_: Any, **__: Any) -> str:
            return "Shipment 734407 failed."

        app.state.agent.invoke = fake_invoke
        app.state.agent.display_for = lambda *_: [shipment_block(DETAILS)]
        shown = client.post(
            "/api/chat",
            headers={"Authorization": "Bearer test-token"},
            json={"message": "734407?", "conversation_id": "c-1"},
        ).json()
        app.state.agent.display_for = lambda *_: []
        plain = client.post(
            "/api/chat",
            headers={"Authorization": "Bearer test-token"},
            json={"message": "hi", "conversation_id": "c-1"},
        ).json()

    block = shown["display"][0]
    assert block["kind"] == "shipment" and block["status"] == "Failed"
    assert block["fields"][0] == {"key": "customerOrder", "value": "PO-77"}
    assert "display" not in plain


def test_text_answers_about_a_shipment_link_to_its_page() -> None:
    for name in ("get_delivery_attempts", "get_shipment_trip", "get_shipment_records"):
        assert read_block(name, {"ok": True, "data": {"shipmentId": 5}}) == {
            "kind": "page", "page": "shipment", "shipment_id": 5}
        assert read_block(name, {"ok": False, "error": "x"}) is None


def test_a_page_is_linked_once() -> None:
    link, card = page_block("shipment", 5), shipment_block({"shipmentId": "5"})
    for blocks in ([link, card], [card, link]):
        store = DisplayStore()
        for block in blocks:
            store.add("t", "1", block)
        assert store.get("t", "1") == [card]
    store = DisplayStore()
    others = [link, page_block("shipment", 6), page_block("trips")]
    for block in [*others, link]:
        store.add("t", "1", block)
    assert store.get("t", "1") == others
