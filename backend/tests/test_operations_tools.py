"""Proof of delivery, packages, edits, trips, drivers, notifications, uploads."""

from datetime import date, datetime
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from app.agent.context import AgentRuntimeContext
from app.agent.graph import ShipmentAgent
from app.agent.progress import TOOL_STEPS
from app.agent.prompts import build_system_prompt
from app.agent.request_size import MORE_REPORTS_TOOL, needs_records
from app.services.deliverando_api import DeliverandoAPIService
from app.tools import report_tools
from app.tools.analysis_tools import AnalysisInput, FindInput
from app.tools.operations_tools import (
    OperationsReportInput,
    OperationsTools,
    ShipmentRecordsInput,
    TripReportInput,
    _mail_error,
    create_operations_tools,
)
from app.tools.report_tools import ReportTools, _answer
from tests.test_analysis_tools import run as run_analysis
from tests.test_shipment_actions import ToolCallingFakeModel, make_settings, tool_call

ALL = ("view_tripsList", "view_driverList", "view_batch")


class FakeDatabase:
    """Answers the permission lookup itself, and the rest from `results`."""

    def __init__(self, *results: list[dict[str, Any]], privileges: Any = ALL) -> None:
        self.results = list(results)
        self.privileges = privileges
        self.lookups = 0
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def select(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        sql % {name: "" for name in params}  # every placeholder has a value
        if "FROM token" in sql:
            self.lookups += 1
            assert params == {"token": "tok"}
            return [{"userId": 42, "privilege": p} for p in self.privileges]
        self.calls.append((sql, params))
        return self.results.pop(0) if self.results else []


async def ask(database: Any, *requests: Any, shippers: Any = ({"id": 3},)) -> list[Any]:
    api = DeliverandoAPIService(make_settings(), httpx.MockTransport(
        lambda r: httpx.Response(200, json=list(shippers))))
    await api.open()
    context = AgentRuntimeContext("tok", api)
    tools = OperationsTools(ReportTools(api, database), database)
    methods = {ShipmentRecordsInput: tools.shipment_records, TripReportInput: tools.trips,
               OperationsReportInput: tools.operations}
    try:
        return [await _answer(methods[type(r)](r, context)) for r in requests]
    finally:
        await api.close()


REQUESTS = [
    *(ShipmentRecordsInput(shipment_id="734407", topic=t)
      for t in ("proof_of_delivery", "packages", "changes")),
    *(TripReportInput(measure=m, group_by=g)
      for m in ("trips", "cost") for g in ("trip", "driver", "month", "status")),
    *(OperationsReportInput(topic=t) for t in (
        "driver_scores", "expiring_documents", "failed_notifications", "upload_errors")),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("request_", REQUESTS)
async def test_every_query_is_limited_to_the_users_shippers(request_: Any) -> None:
    first = [{"shipmentId": 1, "trips": 0, "value": 0}]
    database = FakeDatabase(*([first] if isinstance(request_, TripReportInput) else []))
    if isinstance(request_, TripReportInput):
        database.results = [first, first if request_.measure == "cost" else [], []]
    await ask(database, request_)
    assert database.calls
    for sql, params in database.calls:
        assert "SHIPPER_ID IN %(shippers)s" in sql and params["shippers"] == (3,)

    database = FakeDatabase()
    [result] = await ask(database, request_, shippers=())
    assert result["ok"] is False
    assert database.calls == [] and database.lookups == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(("request_", "privilege"), [
    (TripReportInput(measure="cost"), "view_tripsList"),
    (OperationsReportInput(topic="driver_scores"), "view_driverList"),
    (OperationsReportInput(topic="expiring_documents"), "view_driverList"),
    (OperationsReportInput(topic="upload_errors"), "view_batch"),
])
async def test_a_role_without_the_page_is_refused(request_: Any, privilege: str) -> None:
    others = [p for p in ALL if p != privilege]
    for privileges in (others, [None]):
        database = FakeDatabase(privileges=privileges)
        [result] = await ask(database, request_)
        assert result["ok"] is False and "no access" in result["error"]
        assert database.calls == []
    database = FakeDatabase(privileges=[])  # the token has no live user
    [result] = await ask(database, request_)
    assert result["ok"] is False and database.calls == []


@pytest.mark.asyncio
async def test_permissions_are_reused_for_a_moment() -> None:
    database = FakeDatabase()
    await ask(database, *[OperationsReportInput(topic="upload_errors")] * 3)
    assert database.lookups == 1
    assert all(params["user"] == 42 for _, params in database.calls)


@pytest.mark.asyncio
async def test_a_package_counts_once_with_its_latest_scan() -> None:
    [result] = await ask(FakeDatabase([{"shipmentId": 1}], [
        {"barcode": "A", "tripId": 2, "delivered": 1.0, "declared": 2},
        {"barcode": "B", "tripId": 2, "delivered": 0.0, "declared": 2},
        {"barcode": "A", "tripId": 1, "delivered": 0.0, "declared": 2},
    ]), REQUESTS[1])
    data = result["data"]
    assert (data["packagesOfShipment"], data["scanned"], data["delivered"]) == (2, 2, 1)
    assert data["packages"] == [
        {"barcode": "A", "tripId": 2, "delivered": True},
        {"barcode": "B", "tripId": 2, "delivered": False}]


@pytest.mark.asyncio
async def test_edits_show_old_and_new_values() -> None:
    at = datetime(2026, 12, 2, 9, 30)
    [result] = await ask(FakeDatabase([{"shipmentId": 1}], [  # newest first
        {"changedAt": at, "changedBy": "ana", "deliveryDate": date(2026, 12, 5), "zone": "B"},
        {"changedAt": at, "changedBy": "eva", "deliveryDate": date(2026, 12, 3), "zone": "B"},
        {"changedAt": at, "changedBy": "eva", "deliveryDate": None, "zone": "A"},
    ]), REQUESTS[2])
    assert result["data"]["timesRescheduled"] == 1  # setting the first date is not one
    assert result["data"]["changes"] == [
        {"field": "deliveryDate", "to": "2026-12-03", "at": "2026-12-02 09:30 UTC", "by": "eva"},
        {"field": "zone", "from": "A", "to": "B", "at": "2026-12-02 09:30 UTC", "by": "eva"},
        {"field": "deliveryDate", "from": "2026-12-03", "to": "2026-12-05",
         "at": "2026-12-02 09:30 UTC", "by": "ana"}]


@pytest.mark.asyncio
async def test_cost_leaves_out_trips_shared_with_other_companies() -> None:
    database = FakeDatabase(
        [{"trips": 2, "value": 900}], [{"trips": 1}],
        [{"key0": 5, "label": "Ana", "value": 900, "trips": 2}])
    [result] = await ask(database, TripReportInput(measure="cost", group_by="driver"))
    data = result["data"]
    assert data["total"] == 900 and data["tripsLeftOut"] == 1
    assert data["rows"] == [{"driver": "Ana", "value": 900, "trips": 2}]
    assert "m.others = 0" in database.calls[0][0] and "m.others = 0" in database.calls[2][0]


@pytest.mark.asyncio
async def test_documents_about_to_expire_come_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report_tools, "_today", lambda: date(2026, 12, 23))
    [result] = await ask(FakeDatabase([
        {"driver": "Ana", "licenceExpires": date(2026, 12, 1),
         "inspectionExpires": date(2027, 1, 9), "registrationExpires": None},
        {"driver": "Eva", "licenceExpires": date(2026, 12, 30),
         "inspectionExpires": date(2028, 1, 1), "registrationExpires": date(2020, 1, 1)},
    ]), OperationsReportInput(topic="expiring_documents", within_days=30))
    data = result["data"]
    assert (data["expiringSoon"], data["alreadyExpired"]) == (2, 2)
    assert [d["expires"] for d in data["documents"]] == [
        "2026-12-30", "2027-01-09", "2026-12-01", "2020-01-01"]


@pytest.mark.asyncio
async def test_mail_errors_do_not_name_servers() -> None:
    [result] = await ask(FakeDatabase([
        {"shipmentId": 1, "error": "Couldn't connect to host: smtp.secret.example"},
    ]), OperationsReportInput(topic="failed_notifications", shipment_id=1))
    assert result["data"]["reasons"] == {"the mail server could not be reached": 1}
    assert "secret" not in str(result)
    assert _mail_error("Authentication failed") == "the mail server refused the login"
    assert _mail_error("Illegal address") == "the email address is not valid"
    assert _mail_error(None) == "no reason recorded"


@pytest.mark.asyncio
async def test_what_the_user_types_never_reaches_the_sql() -> None:
    evil = "x' OR 1=1 --"
    database = FakeDatabase()
    await ask(database, OperationsReportInput(topic="driver_scores", driver=evil))
    [(sql, params)] = database.calls
    assert evil not in sql and params["driver"] == evil


@pytest.mark.parametrize(("model", "values"), [
    (ShipmentRecordsInput, {"shipment_id": "1 OR 1=1", "topic": "packages"}),
    (ShipmentRecordsInput, {"shipment_id": "1", "topic": "bank_account"}),
    (TripReportInput, {"measure": "salary"}), (TripReportInput, {"group_by": "t.ID"}),
    (OperationsReportInput, {"topic": "tokens"}),
])
def test_choices_off_the_menu_are_rejected(model: Any, values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        model(**values)


@pytest.mark.asyncio
@pytest.mark.parametrize(("choices", "condition"), [
    ({"over_kg": 15}, "s.WEIGHT > %(over_kg)s"),
    ({"min_attempts": 3}, "s.DELIVERY_ATTEMPTS >= %(min_attempts)s"),
    ({"source": "api"}, "= %(source)s"),
    ({"delivered_over_m": 500}, "> %(delivered_over_m)s"),
    ({"without_photo": True}, "NOT EXISTS (SELECT 1 FROM delivery_images"),
    ({"undelivered_packages": True}, "EXISTS (SELECT 1 FROM packages"),
])
async def test_new_filters(choices: dict[str, Any], condition: str) -> None:
    for method, model in (("find", FindInput), ("analyze", AnalysisInput)):
        result, calls, _ = await run_analysis(method, model(**choices))
        assert result["ok"] is True
        for sql, params in calls:
            assert condition in sql and "s.SHIPPER_ID IN %(shippers)s" in sql
            assert all(params[k] == v for k, v in choices.items() if v is not True)


@pytest.mark.asyncio
async def test_first_attempt_success_is_of_delivered_shipments() -> None:
    _, calls, _ = await run_analysis("analyze", AnalysisInput(measure="first_attempt_percent"))
    assert "s.STATUS = 5" in calls[0][0]


def test_tools_are_described_and_hide_internals() -> None:
    api = DeliverandoAPIService(make_settings())
    database: Any = FakeDatabase()
    prompt = build_system_prompt(can_update_status=False, can_create=False, can_report=True)
    for item in create_operations_tools(ReportTools(api, database), database):
        properties = item.args_schema.model_json_schema()["properties"]  # type: ignore[union-attr]
        assert not {"runtime", "access_token", "sql", "shippers", "user"} & set(properties)
        assert item.name in prompt and item.name in TOOL_STEPS


def test_the_tools_are_sent_only_when_needed() -> None:
    for text in ("Is there a photo of 734407?", "¿Quién recibió el 734407?",
                 "how many trips ran today", "whose licence expires soon"):
        assert needs_records([HumanMessage(text)])
    assert not needs_records([HumanMessage("which zone has the fewest failures?")])
    assert needs_records([tool_call(MORE_REPORTS_TOOL, {}, "c")])
    kinds = {"can_update_status": True, "can_create": True, "can_report": True}
    long, short = (build_system_prompt(**kinds, record_rules=r) for r in (True, False))
    assert "get_trip_report" in long and MORE_REPORTS_TOOL not in long
    assert "get_trip_report" not in short and MORE_REPORTS_TOOL in short
    assert "{records}" not in long + short


@pytest.mark.asyncio
@pytest.mark.parametrize(("question", "opens"), [
    ("How many trips ran today?", False), ("What did we drive today?", True)])
async def test_the_agent_reaches_the_trip_report(
    monkeypatch: pytest.MonkeyPatch, question: str, opens: bool
) -> None:
    database = FakeDatabase([{"trips": 4, "value": 4}])
    monkeypatch.setattr("app.agent.graph.ShipmentDatabase", lambda settings: database)
    sent: list[set[str]] = []

    class Model(ToolCallingFakeModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            sent.append({t.name for t in tools})
            return super().bind_tools(tools, **kwargs)

    settings = make_settings(db_host="h")
    api = DeliverandoAPIService(
        settings, httpx.MockTransport(lambda r: httpx.Response(200, json=[{"id": 3}])))
    await api.open()
    replies = [tool_call(MORE_REPORTS_TOOL, {}, "r0")] if opens else []
    model = Model(messages=iter([
        *replies, tool_call("get_trip_report", {"period": "today"}, "r1"),
        AIMessage(content="4 trips."),
    ]))
    agent = ShipmentAgent(settings, api, model)
    try:
        answer = await agent.invoke(question, "c1", "tok")
    finally:
        await api.close()
    assert answer == "4 trips."
    assert agent.display_for("c1", "tok") == [
        {"kind": "page", "page": "trips", "shipment_id": None}]
    assert ("get_trip_report" in sent[0]) is not opens
    assert "get_trip_report" in sent[-1]
    assert database.calls[0][1]["shippers"] == (3,)
