"""Common questions answered without the model, and database connection reuse."""

from typing import Any

import httpx
import pymysql
import pytest
from langchain_core.messages import AIMessage

from app.agent.graph import ShipmentAgent
from app.agent.progress import Progress, Reply
from app.agent.quick_answers import QuickQuestion, recognise, word
from app.services import shipment_database
from app.services.deliverando_api import DeliverandoAPIService
from app.services.shipment_database import DatabaseError, ShipmentDatabase
from app.tools.report_tools import ReportTools
from app.agent.context import AgentRuntimeContext
from tests.test_shipment_actions import ToolCallingFakeModel, make_settings


@pytest.mark.parametrize(("message", "tool", "args", "language"), [
    ("What is the status of 734407?", "get_shipment_status", {"shipment_id": "734407"}, "en"),
    ("where is my shipment #734407", "get_shipment_status", {"shipment_id": "734407"}, "en"),
    ("¿Cuál es el estado del envío 734407?", "get_shipment_status",
     {"shipment_id": "734407"}, "es"),
    ("¿Dónde está el 734407?", "get_shipment_status", {"shipment_id": "734407"}, "es"),
    ("details of shipment 734407 please", "get_shipment_details",
     {"shipment_id": "734407"}, "en"),
    ("historial 734407", "get_shipment_tracking_history", {"shipment_id": "734407"}, "es"),
    ("show the delivery attempts for 734407", "get_delivery_attempts",
     {"shipment_id": "734407"}, "en"),
    ("who is the driver of 734407", "get_shipment_trip", {"shipment_id": "734407"}, "en"),
    ("How many shipments were created this week?", "get_shipment_status_counts",
     {"period": "this_week", "date_field": "created"}, "en"),
    ("how many shipments were delivered in the last 7 days", "get_shipment_status_counts",
     {"period": "last_7_days", "date_field": "delivery"}, "en"),
    ("¿Cuántos envíos fueron entregados el mes pasado?", "get_shipment_status_counts",
     {"period": "last_month", "date_field": "delivery"}, "es"),
    ("Why did deliveries fail last month?", "get_failed_delivery_reasons",
     {"period": "last_month"}, "en"),
    ("show me the latest 5 shipments", "get_latest_shipments", {"limit": 5}, "en"),
])
def test_plain_questions_are_recognised(
    message: str, tool: str, args: dict[str, Any], language: str
) -> None:
    question = recognise(message, reports_enabled=True)
    assert question is not None
    assert (question.tool, question.args, question.language) == (tool, args, language)


@pytest.mark.parametrize("message", [
    # Changes, or answers to something the assistant asked.
    "734407", "734407 delivered", "mark 734407 as delivered",
    "change the status of 734407", "update status 734407", "status of 734407 to delivered",
    "cancel shipment 734407", "create a shipment", "yes", "si",
    # More than a plain question.
    "status of 734407 and 734408", "why is 734407 late?", "status and trip of 734407",
    "do not show the status of 734407", "status of order 1234567",
    "how many shipments were not delivered today", "how many trips today",
    "how many shipments today and yesterday", "how many packages in Providencia",
    "how many shipments were created on 3 December", "shipments from last month",
    "hello", "",
])
def test_anything_else_goes_to_the_model(message: str) -> None:
    assert recognise(message, reports_enabled=True) is None


def test_report_questions_need_reports() -> None:
    assert recognise("trip of 734407", reports_enabled=False) is None
    assert recognise("status of 734407", reports_enabled=False) is not None


def test_wording() -> None:
    counts = QuickQuestion("get_shipment_status_counts", {}, "es")
    data = {"from": "2026-12-01", "to": "2026-12-23", "total": 7, "statuses": [
        {"status": "Delivered", "statusEs": "Entregado", "count": 7}]}
    assert word(counts, {"ok": True, "data": data}) == (
        "7 envíos creados del 2026-12-01 al 2026-12-23, por estado actual:\nEntregado: 7")
    delivered = QuickQuestion("get_shipment_status_counts", {}, "en", "Delivered")
    assert word(delivered, {"ok": True, "data": {**data, "to": "2026-12-01", "statuses": []}}
                ) == "0 shipments are Delivered, with a delivery date on 2026-12-01."
    entregados = QuickQuestion("get_shipment_status_counts", {}, "es", "Delivered")
    assert "0 envíos en estado Entregado" in word(
        entregados, {"ok": True, "data": {**data, "statuses": []}})
    trip = QuickQuestion("get_shipment_trip", {"shipment_id": "734407"}, "en")
    assert word(trip, {"ok": True, "data": {"trips": [
        {"tripId": 5, "isCurrentTrip": True, "driver": "Ana", "stopNumber": 2}]}}
    ) == "Shipment 734407 is on trip 5.\nDriver: Ana\nStop: 2"
    assert "was not found" in word(
        trip, {"ok": False, "error": "Shipment 734407 was not found."})
    hidden = word(trip, {"ok": False, "error": "internal thing"})
    assert "internal" not in hidden


@pytest.mark.asyncio
async def test_a_quick_answer_uses_no_model_and_is_remembered() -> None:
    seen: list[list[Any]] = []

    class RecordingModel(ToolCallingFakeModel):
        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            seen.append(messages)
            return super()._generate(messages, *args, **kwargs)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer tok"
        return httpx.Response(200, json={"shipmentId": 734407, "statuslabel": "Delivered"})

    settings = make_settings()
    api = DeliverandoAPIService(settings, httpx.MockTransport(handler))
    await api.open()
    agent = ShipmentAgent(
        settings, api, RecordingModel(messages=iter([AIMessage(content="Yes, it is.")])))
    try:
        events = [e async for e in agent.stream("Status of 734407?", "c1", "tok")]
        assert events == [
            Progress("fetching_details"), Reply("Shipment 734407 is: Delivered.")]
        assert seen == []
        assert agent.display_for("c1", "tok")[0]["kind"] == "shipment"
        assert await agent.invoke("Is that one finished?", "c1", "tok") == "Yes, it is."
    finally:
        await api.close()
    kinds = [m.type for m in seen[0]]
    assert kinds == ["system", "human", "ai", "tool", "ai", "human"]


@pytest.mark.asyncio
async def test_the_shipper_list_is_reused_per_user_only() -> None:
    tokens: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        tokens.append(request.headers["Authorization"])
        return httpx.Response(200, json=[{"id": 1 if tokens[-1].endswith("a") else 2}])

    api = DeliverandoAPIService(make_settings(), httpx.MockTransport(handler))
    await api.open()
    reports = ReportTools(api, None)  # type: ignore[arg-type]
    try:
        for token, expected in (("a", (1,)), ("b", (2,)), ("a", (1,))):
            assert await reports._shippers(AgentRuntimeContext(token, api)) == expected
    finally:
        await api.close()
    assert tokens == ["Bearer a", "Bearer b"]


class FakeConnection:
    def __init__(self) -> None:
        self.error: Exception | None = None
        self.closed = False

    def cursor(self) -> "FakeConnection":
        return self

    def __enter__(self) -> "FakeConnection":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def execute(self, sql: str, params: Any) -> None:
        if self.error:
            raise self.error

    def fetchall(self) -> list[dict[str, Any]]:
        return [{"n": 1}]

    def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_connections_are_reused_and_replaced_when_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[FakeConnection] = []

    def connect(**kwargs: Any) -> FakeConnection:
        opened.append(FakeConnection())
        return opened[-1]

    monkeypatch.setattr(pymysql, "connect", connect)
    database = ShipmentDatabase(make_settings(db_host="h"))
    await database.select("SELECT 1", {})
    await database.select("SELECT 1", {})
    assert len(opened) == 1

    opened[0].error = pymysql.OperationalError(2006, "gone away")
    assert await database.select("SELECT 1", {}) == [{"n": 1}]
    assert len(opened) == 2 and opened[0].closed

    # A slow query is not a lost connection: it is not run a second time.
    opened[1].error = pymysql.OperationalError(1969, "max_statement_time exceeded")
    with pytest.raises(DatabaseError):
        await database.select("SELECT 1", {})
    assert len(opened) == 2 and opened[1].closed

    await database.select("SELECT 1", {})
    monkeypatch.setattr(shipment_database, "MAX_IDLE_SECONDS", 0)
    await database.select("SELECT 1", {})
    assert len(opened) == 4 and opened[2].closed
    await database.close()
    assert opened[3].closed
