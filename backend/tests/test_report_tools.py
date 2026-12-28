"""Shipment reports read from the database, limited to the user's shippers."""

from datetime import date, datetime, timedelta
from typing import Any

import httpx
import pymysql
import pytest
from langchain_core.messages import AIMessage

from app.agent.context import AgentRuntimeContext
from app.agent.graph import ShipmentAgent
from app.agent.prompts import build_system_prompt
from app.config import ConfigurationError, Settings
from app.services.deliverando_api import DeliverandoAPIService
from app.services.shipment_database import DatabaseError, ShipmentDatabase
from app.tools import report_tools
from app.tools.report_tools import (
    DateRangeInput,
    ReportTools,
    StatusCountsInput,
    _answer,
    create_report_tools,
)
from tests.test_shipment_actions import ToolCallingFakeModel, make_settings, tool_call

TODAY = date(2026, 12, 23)  # a Wednesday


class FakeDatabase:
    def __init__(self, *results: list[dict[str, Any]]) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def select(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        self.calls.append((sql, params))
        return self.results.pop(0)


async def run(database: Any, call: Any, shippers: Any = None, status: int = 200) -> Any:
    """Run `call(reports, context)` for a user whose token returns `shippers`."""
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/shippers"
        seen.append(request.headers.get("Authorization"))
        return httpx.Response(status, json=[{"id": 7}, {"id": 3}] if shippers is None else shippers)

    api = DeliverandoAPIService(make_settings(), httpx.MockTransport(handler))
    await api.open()
    try:
        result = await _answer(
            call(ReportTools(api, database), AgentRuntimeContext("user-token", api))
        )
    finally:
        await api.close()
    assert seen == ["Bearer user-token"]
    return result


CALLS = [
    lambda r, c: r.status_counts(StatusCountsInput(), c),
    lambda r, c: r.failure_reasons(DateRangeInput(), c),
    lambda r, c: r.delivery_attempts("734407", c),
    lambda r, c: r.trip_info("734407", c),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("call", CALLS)
async def test_every_query_is_limited_to_the_users_shippers(call: Any) -> None:
    database = FakeDatabase([], [])
    await run(database, call)
    assert database.calls
    for sql, params in database.calls:
        assert "SHIPPER_ID IN %(shippers)s" in sql
        assert params["shippers"] == (3, 7)


@pytest.mark.asyncio
@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize(
    ("shippers", "status"),
    [([], 200), ({"message": "x"}, 200), ([{"id": None}], 200), ([], 403), ([], 500)],
)
async def test_no_query_runs_without_a_shipper_list(
    call: Any, shippers: Any, status: int
) -> None:
    database = FakeDatabase()
    result = await run(database, call, shippers, status)
    assert result["ok"] is False
    assert database.calls == []


@pytest.mark.asyncio
async def test_status_counts_per_day(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report_tools, "_today", lambda: TODAY)
    d1, d2 = date(2026, 12, 21), date(2026, 12, 22)
    database = FakeDatabase([
        {"day": d1, "status": "Delivered", "statusEs": "Entregado", "total": 2},
        {"day": d2, "status": "Failed Delivery", "statusEs": None, "total": 1},
        {"day": d2, "status": "Delivered", "statusEs": "Entregado", "total": 5},
    ])
    result = await run(database, lambda r, c: r.status_counts(
        StatusCountsInput(period="this_week", date_field="delivery", by_day=True), c))
    data = result["data"]
    assert (data["from"], data["to"], data["total"]) == ("2026-12-21", "2026-12-23", 8)
    assert data["statuses"][0] == {
        "status": "Delivered", "statusEs": "Entregado", "count": 7}
    assert data["days"][1] == {
        "date": "2026-12-22", "total": 6,
        "statuses": {"Failed Delivery": 1, "Delivered": 5}}
    sql, params = database.calls[0]
    assert "DATE(s.DELIVERY_DATE)" in sql
    assert params["end"] == date(2026, 12, 24)  # the last day is included


@pytest.mark.asyncio
async def test_failures_without_a_reason_are_still_reported() -> None:
    database = FakeDatabase([
        {"code": "RECI", "reason": "Recipient Missed", "reasonEs": "No hay",
         "failures": 3, "shipments": 2},
        {"code": None, "reason": None, "reasonEs": None, "failures": 1, "shipments": 1},
    ])
    data = (await run(database, CALLS[1]))["data"]
    assert data["totalFailures"] == 4
    assert data["reasons"][1] == {
        "reason": "No reason recorded", "failures": 1, "shipments": 1}


@pytest.mark.asyncio
async def test_trip_values_are_readable() -> None:
    database = FakeDatabase(
        [{"shipmentId": 734407, "status": "Delivered", "statusEs": None}],
        [{"tripId": 5, "pickupDate": date(2026, 12, 1), "startTime": timedelta(hours=9),
          "updated": datetime(2026, 12, 1, 8, 5), "driver": "", "isCurrentTrip": 1}],
    )
    data = (await run(database, CALLS[3]))["data"]
    assert data["trips"] == [{
        "tripId": 5, "pickupDate": "2026-12-01", "startTime": "09:00",
        "updated": "2026-12-01 08:05 UTC", "isCurrentTrip": True}]


@pytest.mark.asyncio
@pytest.mark.parametrize("call", CALLS[2:])
async def test_a_shipment_outside_the_users_shippers_is_not_found(call: Any) -> None:
    result = await run(FakeDatabase([], []), call)
    assert result == {"ok": False, "error": "Shipment 734407 was not found."}


@pytest.mark.parametrize(("period", "expected"), [
    (None, (date(2026, 11, 24), TODAY)),
    ("yesterday", (date(2026, 12, 22), date(2026, 12, 22))),
    ("this_week", (date(2026, 12, 21), TODAY)),
    ("last_month", (date(2026, 11, 1), date(2026, 11, 30))),
])
def test_periods(period: Any, expected: tuple[date, date]) -> None:
    assert DateRangeInput(period=period).days(TODAY) == expected


@pytest.mark.parametrize("values", [
    {"date_from": "2026-12-02", "date_to": "2026-12-01"},
    {"date_to": "2026-12-01"},
    {"period": "today", "date_from": "2026-12-01"},
])
def test_bad_ranges_are_rejected(values: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        DateRangeInput(**values)


def test_too_long_a_range_is_refused() -> None:
    long = StatusCountsInput(date_from=date(2026, 1, 1), date_to=date(2026, 3, 1))
    with pytest.raises(report_tools._ReportError, match="31 days"):
        ReportTools._range(long, 31)


@pytest.mark.asyncio
async def test_database_errors_do_not_leak_details(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def refuse(**kwargs: Any) -> None:
        assert "tx_read_only = 1" in kwargs["init_command"]
        assert kwargs["autocommit"] is True
        raise pymysql.OperationalError(1045, "Access denied for 'secret-user'@'host'")

    monkeypatch.setattr(pymysql, "connect", refuse)
    with pytest.raises(DatabaseError) as error:
        await ShipmentDatabase(make_settings(db_host="h")).select("SELECT 1", {})
    assert "secret-user" not in str(error.value) + caplog.text
    assert "1045" in caplog.text


ENV = {
    "ANTHROPIC_API_KEY": "k", "CLAUDE_MODEL": "m",
    "DELIVERANDO_API_URL": "https://api.example.com",
    "ANGULAR_ORIGIN": "http://localhost:4200",
    "DELIVERANDO_SHIPPERS_PATH": "/shippers",
}
DB_ENV = {"CHAT_DB_HOST": "h", "CHAT_DB_NAME": "n", "CHAT_DB_USER": "u",
          "CHAT_DB_PASSWORD": "hidden-pw"}


def test_reports_need_full_settings_and_the_shippers_path() -> None:
    settings = Settings.from_environment({**ENV, **DB_ENV})
    assert settings.reports_enabled and settings.db_port == 3306
    assert "hidden-pw" not in repr(settings)
    assert not Settings.from_environment(ENV).reports_enabled
    no_shippers = {k: v for k, v in ENV.items() if k != "DELIVERANDO_SHIPPERS_PATH"}
    assert not Settings.from_environment({**no_shippers, **DB_ENV}).reports_enabled
    with pytest.raises(ConfigurationError, match="CHAT_DB_USER"):
        Settings.from_environment({**ENV, **DB_ENV, "CHAT_DB_USER": ""})
    with pytest.raises(ConfigurationError, match="CHAT_DB_PORT"):
        Settings.from_environment({**ENV, **DB_ENV, "CHAT_DB_PORT": "x"})


def test_schemas_hide_the_token_and_the_prompt_mentions_enabled_reports() -> None:
    api = DeliverandoAPIService(make_settings())
    for report in create_report_tools(ReportTools(api, FakeDatabase())):  # type: ignore[arg-type]
        properties = report.args_schema.model_json_schema()["properties"]
        assert not {"runtime", "access_token", "sql", "shippers"} & set(properties)
        assert report.name in build_system_prompt(
            can_update_status=False, can_create=False, can_report=True)
        assert report.name not in build_system_prompt(
            can_update_status=False, can_create=False)


@pytest.mark.asyncio
async def test_agent_answers_from_a_report(monkeypatch: pytest.MonkeyPatch) -> None:
    database = FakeDatabase(
        [{"day": None, "status": "Delivered", "statusEs": None, "total": 4}])
    monkeypatch.setattr("app.agent.graph.ShipmentDatabase", lambda settings: database)
    settings = make_settings(db_host="h")
    api = DeliverandoAPIService(
        settings, httpx.MockTransport(lambda r: httpx.Response(200, json=[{"id": 9}])))
    await api.open()
    model = ToolCallingFakeModel(messages=iter([
        tool_call("get_shipment_status_counts", {"period": "today"}, "r1"),
        AIMessage(content="4 delivered."),
    ]))
    try:
        answer = await ShipmentAgent(settings, api, model).invoke("Any news on today?", "c1", "tok")
    finally:
        await api.close()
    assert answer == "4 delivered."
    assert database.calls[0][1]["shippers"] == (9,)
