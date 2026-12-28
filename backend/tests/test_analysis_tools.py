"""Flexible questions built from fixed choices, and smaller model requests."""

from datetime import date
from typing import Any, get_args

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from app.agent.context import AgentRuntimeContext
from app.agent.graph import ShipmentAgent
from app.agent.request_size import CREATION_TOOLS, START_TOOL, needs_creation
from app.services.deliverando_api import DeliverandoAPIService
from app.tools import report_tools
from app.tools.analysis_tools import (
    _STATUS_IDS,
    AnalysisInput,
    AnalysisTools,
    FindInput,
    Group,
    Measure,
    match_name,
    previous_range,
)
from app.tools.report_tools import ReportTools, _answer
from tests.test_shipment_actions import ToolCallingFakeModel, make_settings, tool_call

ZONES = [{"id": 1, "name": "Ñuñoa"}, {"id": 2, "name": "Las Condes"},
         {"id": 3, "name": "San Miguel"}, {"id": 4, "name": "San Ramón"}]


class FakeDatabase:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def select(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        self.calls.append((sql, params))
        sql % {name: "" for name in params}  # every placeholder has a value
        if " AS name FROM" in sql:
            return ZONES
        if "AS total" in sql:
            return [{"total": 1}]
        if "addressStateZone" in sql:
            return [{"shipmentId": 9, "statusEn": "On Hold"}]
        row = {"key0": 1, "key1": 2, "value": 5, "shipments": 5}
        return [row | {group: "x" for group in get_args(Group)}]


async def run(method: str, request: Any, shippers: Any = ({"id": 3},)) -> Any:
    database = FakeDatabase()
    api = DeliverandoAPIService(make_settings(), httpx.MockTransport(
        lambda r: httpx.Response(200, json=list(shippers))))
    await api.open()
    context = AgentRuntimeContext("tok", api, thread_id="t", turn_id="1")
    try:
        tools = AnalysisTools(ReportTools(api, database), database)  # type: ignore[arg-type]
        result = await _answer(getattr(tools, method)(request, context))
    finally:
        await api.close()
    return result, database.calls, context


@pytest.mark.asyncio
@pytest.mark.parametrize(("measure", "group"), [
    (measure, group) for measure in get_args(Measure) for group in get_args(Group)
    if group != "failure_reason" or measure == "failed_deliveries"
])
async def test_every_choice_is_limited_to_the_users_shippers(measure: Any, group: Any) -> None:
    result, calls, _ = await run("analyze", AnalysisInput(measure=measure, group_by=[group]))
    assert result["ok"] is True and len(calls) == 2
    for sql, params in calls:
        assert "WHERE s.SHIPPER_ID IN %(shippers)s AND" in sql
        assert " OR " not in sql
        assert params["shippers"] == (3,)


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "request_"), [
    ("analyze", AnalysisInput(zone="nunoa")), ("find", FindInput())])
async def test_nothing_runs_without_shippers(method: str, request_: Any) -> None:
    result, calls, _ = await run(method, request_, shippers=())
    assert result["ok"] is False and calls == []


@pytest.mark.asyncio
async def test_what_the_user_types_never_reaches_the_sql() -> None:
    evil = "x' OR 1=1 --"
    result, calls, _ = await run("analyze", AnalysisInput(driver=evil, group_by=["driver"]))
    assert result["ok"] is True
    assert all(evil not in sql and params["driver"] == evil for sql, params in calls)
    result, calls, _ = await run("analyze", AnalysisInput(zone=evil))
    assert result["ok"] is False and len(calls) == 1  # only the list of zones


@pytest.mark.parametrize("choices", [
    {"measure": "password"}, {"group_by": ["PWD_HASH"]}, {"group_by": ["zone", "zone"]},
    {"group_by": ["zone", "driver", "day"]}, {"status": ["1); DROP"]},
    {"measure": "shipments", "group_by": ["failure_reason"]},
    {"group_by": ["day"], "compare_previous": True}, {"limit": 1000},
])
def test_choices_off_the_menu_are_rejected(choices: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        AnalysisInput(**choices)


def test_status_numbers() -> None:
    assert (_STATUS_IDS["delivered"], _STATUS_IDS["failed"], _STATUS_IDS["cancelled"],
            _STATUS_IDS["in_transit"], _STATUS_IDS["picked_up_at_store"]) == (5, 7, 9, 14, 19)


@pytest.mark.asyncio
async def test_comparison_and_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report_tools, "_today", lambda: date(2026, 12, 23))
    result, calls, _ = await run("analyze", AnalysisInput(
        period="this_month", zone="comuna de Las Condes", overdue=True,
        group_by=["shipper"], compare_previous=True))
    data = result["data"]
    assert data["previous"] == {"from": "2026-11-01", "to": "2026-11-23", "total": 5}
    assert data["rows"] == [{"shipper": "x", "value": 5, "previous": 5}]
    assert "Overdue" in data["meaning"]
    assert all(params["zone"] == (2,) for _, params in calls[1:])


@pytest.mark.asyncio
async def test_found_shipments_are_shown_as_a_table() -> None:
    result, _, context = await run("find", FindInput(status=["on_hold"]))
    assert result["data"]["totalCount"] == 1
    block = context.display.get("t", "1")[0]
    assert block["kind"] == "shipments" and block["rows"][0]["shipmentId"] == 9


def test_names() -> None:
    assert match_name("NUNOA", ZONES, "zone") == (1,)
    assert match_name("condes", ZONES, "zone") == (2,)
    with pytest.raises(report_tools._ReportError, match="San Miguel, San Ramón"):
        match_name("san", ZONES, "zone")
    with pytest.raises(report_tools._ReportError, match="Similar: Las Condes"):
        match_name("Las Condez", ZONES, "zone")


@pytest.mark.parametrize(("period", "start", "last", "expected"), [
    ("this_month", (2026, 3, 1), (2026, 3, 31), ((2026, 2, 1), (2026, 2, 28))),
    ("last_month", (2026, 11, 1), (2026, 11, 30), ((2026, 10, 1), (2026, 10, 31))),
    ("this_week", (2026, 12, 21), (2026, 12, 23), ((2026, 12, 14), (2026, 12, 16))),
    ("this_year", (2028, 1, 1), (2028, 2, 29), ((2027, 1, 1), (2027, 2, 28))),
    (None, (2026, 12, 11), (2026, 12, 20), ((2026, 12, 1), (2026, 12, 10))),
])
def test_previous_period(period: Any, start: Any, last: Any, expected: Any) -> None:
    assert previous_range(period, date(*start), date(*last)) == tuple(
        date(*d) for d in expected)


def test_creation_rules_are_sent_only_when_needed() -> None:
    ask = [HumanMessage("which zone has the most failed deliveries?")]
    assert not needs_creation(ask)
    assert not needs_creation([HumanMessage("mark 734407 as delivered")])
    for text in ("create a shipment", "quiero enviar 2 cajas", "send a box to Ana",
                 "[Uploaded spreadsheet x]"):
        assert needs_creation([HumanMessage(text), AIMessage("ok"), *ask])


@pytest.mark.asyncio
async def test_the_model_can_ask_for_the_creation_rules() -> None:
    seen: list[tuple[set[str], int]] = []
    bound: list[set[str]] = [set()]

    class Model(ToolCallingFakeModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            bound[0] = {t.name for t in tools}
            return self

        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            seen.append((bound[0], len(messages[0].content)))
            return super()._generate(messages, *args, **kwargs)

    settings = make_settings()
    api = DeliverandoAPIService(settings, httpx.MockTransport(lambda r: httpx.Response(404)))
    await api.open()
    agent = ShipmentAgent(settings, api, Model(messages=iter([
        AIMessage(content="Hi!"), tool_call(START_TOOL, {}, "s1"),
        AIMessage(content="Which type?"), AIMessage(content="Fine."),
    ])))
    try:
        await agent.invoke("hello", "c", "tok")
        await agent.invoke("a box has to go to Ana", "c", "tok")
        await agent.invoke("standard", "c", "tok")
    finally:
        await api.close()
    assert [CREATION_TOOLS <= tools for tools, _ in seen] == [False, False, True, True]
    assert [START_TOOL in tools for tools, _ in seen] == [True, True, False, False]
    assert seen[0][1] < seen[2][1]
