"""Rankings, lists, comparisons and the like, answered without the model."""

from datetime import date
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from app.agent.graph import ShipmentAgent
from app.agent.quick_reports import recognise_report
from app.tools import report_tools
from tests.test_chat_progress import collect, steps
from tests.test_shipment_actions import (
    FakeDeliverando,
    ToolCallingFakeModel,
    make_settings,
    open_api,
)
from tests.test_shipment_upload import sheet_of, shipment_row


@pytest.mark.parametrize(("message", "kind", "language", "args"), [
    ("Compare this month with last month", "compare", "en", {"period": "this_month"}),
    ("this week vs last week", "compare", "en", {"period": "this_week"}),
    ("Compara este mes con el mes pasado", "compare", "es", {"period": "this_month"}),
    ("Which zone has the most failed deliveries this month?", "rank", "en",
     {"measure": "failed_deliveries", "group_by": ["zone"], "period": "this_month"}),
    ("Show me shipments by region", "rank", "en", {"group_by": ["region"], "period": None}),
    ("Who is the best driver this month?", "rank", "en", {
        "status": ["delivered"], "date_field": "delivery", "group_by": ["driver"],
        "period": "this_month"}),
    ("¿Qué comuna tiene más entregas fallidas esta semana?", "rank", "es",
     {"measure": "failed_deliveries", "group_by": ["zone"], "period": "this_week"}),
    ("Which shipments are overdue?", "list", "en",
     {"overdue": True, "date_field": "delivery", "period": None}),
    ("shipments in transit today", "list", "en",
     {"status": ["in_transit"], "period": "today"}),
    ("Muéstrame los envíos fallidos en Ñuñoa este mes", "list", "es",
     {"status": ["failed"], "date_field": "delivery", "period": "this_month"}),
    ("Why is 734407 late?", "why", "en", {"shipment_id": "734407"}),
    ("¿Por qué está atrasado el envío 734407?", "why", "es", {"shipment_id": "734407"}),
    ("status of 734407 and 734408", "several", "en",
     {"shipment_ids": ["734407", "734408"]}),
])
def test_whole_sentences_are_recognised(
    message: str, kind: str, language: str, args: dict[str, Any]
) -> None:
    question = recognise_report(message)
    assert question is not None
    assert (question.kind, question.language, question.args) == (kind, language, args)


@pytest.mark.parametrize("message", [
    "compare this month with last week", "compare zones this month with last month",
    "compare this month with last month for Walmart",
    "which zone has the fewest failed deliveries",
    "which zone has the most failed deliveries for Walmart",
    "best driver in Providencia", "best region", "failed shipments today and yesterday",
    "failed shipments over 5 kg", "is 734407 late because of rain?",
    "why was 734407 created", "mark 734407 and 734408 as delivered",
    "compare the status of 734407 and 734408 yesterday", "hello", "",
])
def test_anything_more_goes_to_the_model(message: str) -> None:
    assert recognise_report(message) is None


class Database:
    """Answers each kind of query with rows of the right shape."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def select(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        self.calls.append((sql, params))
        if " AS name FROM" in sql:
            return [{"id": 1, "name": "Ñuñoa"}, {"id": 2, "name": "Providencia"}]
        if "AS attempt" in sql:
            return [{"attempt": 1, "deliveryDate": date(2026, 12, 3),
                     "status": "Failed Delivery", "failedReason": "Nobody home"}]
        if "statusEs" in sql:
            return [{"shipmentId": 734407, "status": "Failed Delivery"}]
        if "AS total" in sql:
            return [{"total": 3}]
        if "addressStateZone" in sql:
            return [{"shipmentId": 9, "statusEn": "Failed Delivery"}]
        return [{"key0": 1, "zone": "Providencia", "value": 5, "shipments": 5}]


async def ask(
    monkeypatch: pytest.MonkeyPatch, *messages: str, replies: tuple[str, ...] = ()
) -> tuple[list[str], Database, ShipmentAgent]:
    monkeypatch.setattr(report_tools, "_today", lambda: date(2026, 12, 15))
    fake, database = FakeDeliverando(), Database()
    api = await open_api(fake)
    settings = make_settings(db_host="db", db_name="n", db_user="u", db_password="p")
    try:
        agent = ShipmentAgent(settings, api, model=ToolCallingFakeModel(
            messages=iter([AIMessage(content=r) for r in replies])))
        assert agent._quick_reports is not None
        monkeypatch.setattr(agent._database, "select", database.select)
        return [await agent.invoke(m, "c", "tok") for m in messages], database, agent
    finally:
        await api.close()


async def test_answers_are_worded_without_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    answers, _, _ = await ask(
        monkeypatch,
        "Compare this month with last month",
        "Which zone has the most failed deliveries this month?",
        "Why is 734407 late?",
    )
    assert answers[0] == (
        "Comparing 2026-12-01 to 2026-12-15 with 2026-11-01 to 2026-11-15:\n"
        "Shipments created: 5 (before 5)\nOf those, delivered: 5.0% (before 5.0%)\n"
        "Failed deliveries: 5 (before 5)"
    )
    assert answers[1] == (
        "Failed deliveries by comuna, from 2026-12-01 to 2026-12-15:\n"
        "Providencia: 5\nTotal: 5")
    assert answers[2] == (
        "Delivery attempts of shipment 734407 (Failed Delivery):\n"
        "1. 2026-12-03, Failed Delivery, Nobody home")


async def test_a_list_is_limited_to_the_named_comuna(monkeypatch: pytest.MonkeyPatch) -> None:
    answers, database, agent = await ask(monkeypatch, "failed shipments in nunoa this month")
    assert answers == [
        "3 failed shipments in Ñuñoa, with a delivery date from 2026-12-01 to "
        "2026-12-15; showing the newest 1:"]
    listed = next(params for sql, params in database.calls if "addressStateZone" in sql)
    assert listed["zone"] == (1,) and listed["statuses"] == (7,)
    assert agent.display_for("c", "tok")


async def test_an_unknown_place_goes_to_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    answers, _, _ = await ask(
        monkeypatch, "failed shipments in Providencia by driver Juan", replies=("Model.",))
    assert answers == ["Model."]


async def test_several_shipments_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    answers, _, agent = await ask(monkeypatch, "status of 734407 and 734408")
    assert [line.split(" ")[1] for line in answers[0].split("\n")] == ["734407", "734408"]
    assert len(agent.display_for("c", "tok")) == 2


@pytest.mark.parametrize("reason", ["pick", "no reason"])
async def test_a_failure_asks_for_its_reason_with_buttons(reason: str) -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    try:
        agent = ShipmentAgent(
            make_settings(), api, model=ToolCallingFakeModel(messages=iter([])))
        asked = await agent.invoke("Mark 734407 as failed", "c", "tok")
        assert asked.startswith("What is the reason for changing shipment 734407 to Failed")
        options = agent.suggestions_for("c", "tok")
        assert options is not None and options.field == "failed_reason"
        assert not agent.awaits_confirmation("c", "tok")
        picked = options.options[0].value
        await agent.invoke(picked if reason == "pick" else reason, "c", "tok")
        assert agent.awaits_confirmation("c", "tok")
        fields = {f["key"]: f["value"] for f in agent.display_for("c", "tok")[0]["fields"]}
        assert fields.get("reason") == (picked if reason == "pick" else None)
        assert "/status-update" not in fake.paths()
        await agent.invoke("yes", "c", "tok")
    finally:
        await api.close()
    assert fake.paths().count("/status-update") == 1


async def test_a_reason_in_other_words_goes_to_the_model() -> None:
    api = await open_api(FakeDeliverando())
    try:
        agent = ShipmentAgent(make_settings(), api, model=ToolCallingFakeModel(
            messages=iter([AIMessage(content="Model.")])))
        await agent.invoke("Mark 734407 as failed", "c", "tok")
        assert await agent.invoke("a dog was in the way", "c", "tok") == "Model."
        assert not agent.awaits_confirmation("c", "tok")
    finally:
        await api.close()


async def test_a_file_alone_is_checked_and_created_without_the_model() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    sheet = sheet_of(shipment_row("P1"), shipment_row("P2"), shipment_row("P3", Zone="Atlantis"))
    try:
        agent = ShipmentAgent(
            make_settings(), api, model=ToolCallingFakeModel(messages=iter([])))
        checked = steps(await collect(agent.stream("", "c", "tok", sheet=sheet)))
        assert checked == ["reading_file", "validating", (
            "reply",
            "Shipments ready to create: 2 of 3. Rows with problems: 1; they are skipped "
            "if you confirm. Do you want to create them?")]
        assert agent.display_for("c", "tok")[0]["problems"]
        assert "/save" not in fake.paths()
        assert await agent.invoke("yes", "c", "tok") == "Done. Shipments created: 2."
    finally:
        await api.close()
    assert fake.paths().count("/save") == 2
