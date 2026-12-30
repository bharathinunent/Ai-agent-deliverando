"""Free-form input (feedback #14) and pick-from-list suggestions (feedback #15)."""

from datetime import date, timedelta
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest
from langchain_core.messages import AIMessage

from app.agent.context import AgentRuntimeContext
from app.agent.graph import ShipmentAgent, _thread_id
from app.agent.intents import needs_shipment_type
from app.agent.pending_actions import PendingActionStore
from app.agent.progress import Progress
from app.agent.suggestions import SuggestedOption, Suggestions, SuggestionStore
from app.main import create_app
from app.tools.natural_input import (
    parse_count,
    parse_date,
    parse_hour,
    parse_phone,
    parse_weight_kg,
    split_window,
)
from app.tools.shipment_actions import (
    FieldOptionsInput,
    ShipmentActionTools,
    StatusUpdateInput,
    PACKAGE_OPTION_LABELS,
    _match,
    _package_option,
    shipment_type_code,
)
from tests.test_shipment_actions import (
    ZONES,
    FakeDeliverando,
    ToolCallingFakeModel,
    create_request,
    make_settings,
    open_api,
    tool_call,
)

# A Wednesday.
TODAY = date(2026, 12, 9)


def ctx(api: Any, suggestions: SuggestionStore, turn: str = "turn-1") -> AgentRuntimeContext:
    return AgentRuntimeContext(
        "user-token", api, thread_id="thread-1", turn_id=turn,
        pending_actions=PendingActionStore(), suggestions=suggestions,
    )


# --------------------------------------------------------------------------- #
# Values written the way people write them
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-12-24", date(2026, 12, 24)),
        ("24/12/2026", date(2026, 12, 24)),
        ("24-12-26", date(2026, 12, 24)),
        ("24/12", date(2026, 12, 24)),
        ("12/24/2026", date(2026, 12, 24)),  # month first only when it must be
        ("today", TODAY),
        ("Hoy", TODAY),
        ("tomorrow", TODAY + timedelta(days=1)),
        ("Mañana", TODAY + timedelta(days=1)),
        ("pasado mañana", TODAY + timedelta(days=2)),
        ("in 3 days", TODAY + timedelta(days=3)),
        ("en dos días", TODAY + timedelta(days=2)),
        ("friday", date(2026, 12, 11)),
        ("el viernes", date(2026, 12, 11)),
        ("wednesday", TODAY),
        ("next wednesday", date(2026, 12, 16)),
        ("lunes próximo", date(2026, 12, 14)),
        ("24 Dec", date(2026, 12, 24)),
        ("December 24th, 2026", date(2026, 12, 24)),
        ("24 de diciembre", date(2026, 12, 24)),
        ("martes 5 de enero", date(2027, 1, 5)),  # already past this year
        ("5 Jan", date(2027, 1, 5)),
    ],
)
def test_dates_in_everyday_words(text: str, expected: date) -> None:
    assert parse_date(text, TODAY) == expected


def test_unreadable_date_is_left_for_validation() -> None:
    assert parse_date("whenever you can", TODAY) == "whenever you can"
    assert parse_date("31/02/2026", TODAY) == "31/02/2026"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("+56 9 1234 5678", "+56912345678"),
        ("9 1234 5678", "+56912345678"),
        ("912345678", "+56912345678"),
        ("56912345678", "+56912345678"),
        ("0056912345678", "+56912345678"),
        ("(+56) 9-1234-5678", "+56912345678"),
    ],
)
def test_phones_get_the_country_code(text: str, expected: str) -> None:
    assert parse_phone(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("3", 3), ("3 boxes", 3), ("two", 2), ("dos bultos", 2), ("a box", 1), ("una caja", 1)],
)
def test_package_counts_in_words(text: str, expected: int) -> None:
    assert parse_count(text) == expected


def test_weights_and_hours() -> None:
    assert parse_weight_kg("2,5 kg") == 2.5
    assert parse_weight_kg("1500 g") == 1.5
    assert parse_hour("10am") == "10:00"
    assert parse_hour("3 pm") == "15:00"
    assert parse_hour("15 hrs") == "15:00"
    assert parse_hour("10.00") == "10:00"
    with pytest.raises(ValueError):
        parse_hour("10:30")
    assert split_window("10am to 3pm") == ("10am", "3pm")
    assert split_window("entre 10 y 16") == ("10", "16")
    assert split_window("10-15") == ("10", "15")
    assert split_window("from 11") == ("11", None)


def test_shipment_written_freely_is_normalised() -> None:
    shipment = create_request(
        shipment_type="standard shipment",
        recipient_first_name=None,
        recipient_last_name=None,
        recipient_name="Juan Pérez Soto",
        recipient_phone="9 8765 4321",
        number_of_packages="two boxes",
        pickup_date="tomorrow",
        delivery_start_time=None,
        delivery_window="10am to 3pm",
        notify_by_phone="sí",
    )
    assert shipment.shipment_type == "STANDARD"
    assert (shipment.recipient_first_name, shipment.recipient_last_name) == (
        "Juan", "Pérez Soto"
    )
    assert shipment.recipient_phone == "+56987654321"
    assert shipment.number_of_packages == 2
    assert shipment.pickup_date == date.today() + timedelta(days=1)
    assert (shipment.delivery_start_time, shipment.delivery_end_time) == ("10:00", "15:00")
    assert shipment.notify_by_phone is True


def test_full_name_given_as_first_name_is_split() -> None:
    shipment = create_request(recipient_first_name="Ana María", recipient_last_name=None)
    assert (shipment.recipient_first_name, shipment.recipient_last_name) == ("Ana", "María")


@pytest.mark.parametrize(
    ("text", "code"),
    [("a return", "REVERSE"), ("transfer between stores", "TRANSFER"),
     ("envío punto a punto", "SPOT"), ("Devolución", "REVERSE")],
)
def test_shipment_type_in_words(text: str, code: str) -> None:
    assert shipment_type_code(text) == code


# --------------------------------------------------------------------------- #
# Names: misspelt, with extra words, or a weight for the package
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Providenca", "Providencia"),          # typo
        ("comuna de Providencia", "Providencia"),  # extra words
        ("las condes chile", "Las Condes"),
    ],
)
def test_zone_names_are_matched_loosely(text: str, expected: str) -> None:
    zone, candidates = _match(ZONES, text, ("zoneName",))
    assert zone is not None and zone["zoneName"] == expected
    assert candidates == []


def test_unrelated_text_matches_nothing() -> None:
    assert _match(ZONES, "Valdivia", ("zoneName",)) == (None, [])


@pytest.mark.asyncio
async def test_messy_input_prepares_a_shipment() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    tools = ShipmentActionTools(api)
    try:
        result = await tools.prepare_shipment_creation(
            create_request(
                state="Región Metropolitana", zone="Providenca",
                recipient_phone="9 1234 5678", pickup_date="mañana",
            ),
            ctx(api, SuggestionStore()),
        )
    finally:
        await api.close()
    assert result["ok"] is True
    assert result["summary"]["zone"] == "Providencia"
    assert result["summary"]["state"] == "Metropolitana"
    assert result["summary"]["phone"] == "+56912345678"


@pytest.mark.asyncio
async def test_package_type_is_found_from_a_weight() -> None:
    api = await open_api(FakeDeliverando())
    tools = ShipmentActionTools(api)
    try:
        result = await tools.prepare_shipment_creation(
            create_request(package_type="7 kg"), ctx(api, SuggestionStore())
        )
    finally:
        await api.close()
    assert result["ok"] is True
    assert result["summary"]["packages"] == "2 x Between 4 and 9 kg"


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        ("Between 4 and 9 kg", (9, None)),
        ("between 15 and 20 KG", (20, None)),
        ("9", (9, None)),
        ("custom", (5, None)),
        ("Personalizar", (5, None)),
        ("4 kg", (4, None)),
        ("4.5 kg", (9, None)),
        ("25 kg", (5, 25.0)),
        ("Pequeño", None),
    ],
)
def test_package_option_follows_the_web_pages_weight_picker(
    said: str, expected: tuple[int, float | None] | None
) -> None:
    assert _package_option(said) == expected


def test_package_type_options_are_the_web_pages_weight_bands() -> None:
    assert list(PACKAGE_OPTION_LABELS.values()) == [
        "Between 0 and 4 kg", "Between 4 and 9 kg", "Between 9 and 15 kg",
        "Between 15 and 20 kg", "Custom",
    ]


# --------------------------------------------------------------------------- #
# Options to pick from
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_unknown_zone_offers_the_closest_zones_first() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    tools = ShipmentActionTools(api)
    try:
        result = await tools.prepare_shipment_creation(
            create_request(zone="Las Contes Altas"), ctx(api, SuggestionStore())
        )
    finally:
        await api.close()
    assert result["ok"] is False
    suggestion = result["_suggest"]
    assert suggestion.field == "zone"
    assert suggestion.options[0] == SuggestedOption("Las Condes", "Las Condes")
    assert {o.value for o in suggestion.options} == {z["zoneName"] for z in ZONES}


@pytest.mark.asyncio
async def test_ambiguous_shipper_offers_only_the_candidates_as_buttons() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    tools = ShipmentActionTools(api)
    try:
        result = await tools.prepare_shipment_creation(
            create_request(shipper="ACME"), ctx(api, SuggestionStore())
        )
        # A picked button matches the shipper exactly.
        picked = await tools.prepare_shipment_creation(
            create_request(shipper=result["_suggest"].options[1].value),
            ctx(api, SuggestionStore()),
        )
    finally:
        await api.close()
    assert [o.label for o in result["_suggest"].options] == [
        "Main Store (ACME)", "Outlet (ACME)"
    ]
    assert picked["ok"] is True
    assert picked["summary"]["shipper"] == "ACME|Outlet"


@pytest.mark.asyncio
async def test_field_options_lists_values_and_records_buttons() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    tools = ShipmentActionTools(api)
    try:
        zones = await tools.field_options(
            FieldOptionsInput(field="zone", state="metropolitana"), ctx(api, SuggestionStore())
        )
        no_region = await tools.field_options(
            FieldOptionsInput(field="zone"), ctx(api, SuggestionStore())
        )
        statuses = await tools.field_options(
            FieldOptionsInput(field="status"), ctx(api, SuggestionStore())
        )
        shippers = await tools.field_options(
            FieldOptionsInput(field="shipper", query="out"), ctx(api, SuggestionStore())
        )
        hours = await tools.field_options(
            FieldOptionsInput(field="delivery_start_time"), ctx(api, SuggestionStore())
        )
    finally:
        await api.close()
    assert zones["options"] == ["Providencia", "Las Condes", "Peñalolén"]
    assert zones["_suggest"].field == "zone"
    assert no_region["ok"] is False and no_region["_suggest"].field == "state"
    assert statuses["options"] == ["Created", "Delivered", "Failed"]  # hidden one left out
    assert shippers["options"] == ["Outlet (ACME)"]
    assert hours["options"][0] == "10:00"


def test_store_keeps_only_the_latest_turn() -> None:
    store = SuggestionStore()
    options = Suggestions("zone", (SuggestedOption("Providencia", "Providencia"),))
    store.put("thread", "turn-1", options)
    assert store.get("thread", "turn-1") == options
    assert store.get("thread", "turn-2") is None
    store.clear("thread", "turn-2")  # another turn's clear changes nothing
    assert store.get("thread", "turn-1") == options
    store.clear("thread", "turn-1")
    assert store.get("thread", "turn-1") is None


@pytest.mark.asyncio
async def test_agent_reply_carries_buttons_until_the_value_is_settled() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)

    def replies() -> Any:
        # Turn 1: the user did not say which status.
        yield tool_call("get_field_options", {"field": "status"}, "o1")
        yield AIMessage(content="Which status? For example Delivered or Failed.")
        # Turn 2: an unknown status, then the model retries with a match.
        yield tool_call(
            "prepare_shipment_status_update",
            {"shipment_id": "734407", "status": "Lost"}, "p1",
        )
        yield tool_call(
            "prepare_shipment_status_update",
            {"shipment_id": "734407", "status": "Delivered"}, "p2",
        )
        yield AIMessage(content="Shall I mark 734407 as Delivered?")

    try:
        agent = ShipmentAgent(
            make_settings(), api, model=ToolCallingFakeModel(messages=replies())
        )
        await agent.invoke("The status of 734407 is wrong, change it", "conv-1", "secret")
        offered = agent.suggestions_for("conv-1", "secret")
        other_user = agent.suggestions_for("conv-1", "someone-else")
        await agent.invoke("make it lost", "conv-1", "secret")
        after_prepare = agent.suggestions_for("conv-1", "secret")
    finally:
        await api.close()

    assert offered is not None and offered.field == "status"
    assert [o.value for o in offered.options] == ["Created", "Delivered", "Failed"]
    assert other_user is None
    # Settled and awaiting Confirm / Cancel: no value buttons any more.
    assert after_prepare is None


@pytest.mark.asyncio
async def test_status_typo_is_understood() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    tools = ShipmentActionTools(api)
    try:
        result = await tools.prepare_status_update(
            StatusUpdateInput(shipment_id="734407", status="delivred"),
            ctx(api, SuggestionStore()),
        )
    finally:
        await api.close()
    assert result["ok"] is True
    assert result["summary"]["newStatus"] == "Delivered"


def test_chat_response_includes_suggestions_only_when_there_are_some() -> None:
    app = create_app(
        make_settings(),
        deliverando_transport=httpx.MockTransport(lambda _: httpx.Response(204)),
    )
    with TestClient(app) as client:

        async def fake_invoke(*_: Any, **__: Any) -> str:
            return "Which zone?"

        app.state.agent.invoke = fake_invoke
        app.state.agent.awaits_confirmation = lambda *_: False
        app.state.agent.suggestions_for = lambda *_: Suggestions(
            "zone", (SuggestedOption("Providencia", "Providencia"),)
        )
        with_options = client.post(
            "/api/chat",
            headers={"Authorization": "Bearer test-token"},
            json={"message": "new shipment", "conversation_id": "c-1"},
        )
        app.state.agent.suggestions_for = lambda *_: None
        without = client.post(
            "/api/chat",
            headers={"Authorization": "Bearer test-token"},
            json={"message": "hi", "conversation_id": "c-1"},
        )

    assert with_options.json()["suggestions"] == {
        "field": "zone",
        "options": [{"value": "Providencia", "label": "Providencia"}],
    }
    assert "suggestions" not in without.json()


# --------------------------------------------------------------------------- #
# Creating a shipment starts with its type
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "message",
    ["create a shipment", "Create new shipment", "quiero crear un envío",
     "nuevo despacho para mañana", "make a delivery for Juan Pérez"],
)
def test_a_request_to_create_without_a_type_needs_one(message: str) -> None:
    assert needs_shipment_type(message)


@pytest.mark.parametrize(
    "message",
    ["create a reverse shipment", "crear un envío de devolución",
     "new transfer shipment", "create a standard shipment",
     "where is shipment 734407?", "new status for shipment 734407",
     "show my latest shipments", "hello"],
)
def test_other_messages_do_not_ask_for_a_type(message: str) -> None:
    assert not needs_shipment_type(message)


@pytest.mark.asyncio
async def test_create_request_offers_shipment_types_as_buttons() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)

    def replies() -> Any:
        yield AIMessage(content="Which type of shipment? Standard, Transfer, Spot or Reverse.")
        yield AIMessage(content="Here are your latest shipments.")

    try:
        agent = ShipmentAgent(
            make_settings(), api, model=ToolCallingFakeModel(messages=replies())
        )
        events = [e async for e in agent.stream("create a shipment for Ana", "conv-1", "secret")]
        offered = agent.suggestions_for("conv-1", "secret")
        state = await agent._graph.aget_state(
            {"configurable": {"thread_id": _thread_id("conv-1", "secret")}}
        )
        await agent.invoke("show my latest shipments", "conv-1", "secret")
        later = agent.suggestions_for("conv-1", "secret")
    finally:
        await api.close()

    assert offered is not None and offered.field == "shipment_type"
    assert [o.value for o in offered.options] == ["Standard", "Transfer", "Spot", "Reverse"]
    assert events[0] == Progress("loading_options")
    assert state.values["messages"][0].content.startswith(
        "[Shipment types the user can choose, shown to them as buttons: "
        "Standard, Transfer, Spot, Reverse."
    )
    assert later is None  # the buttons belong to that one answer


@pytest.mark.asyncio
async def test_no_type_buttons_when_creation_is_disabled() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    try:
        agent = ShipmentAgent(
            make_settings(shipment_create_path=None), api,
            model=ToolCallingFakeModel(messages=iter([AIMessage(content="I can't.")])),
        )
        await agent.invoke("create a shipment", "conv-1", "secret")
        offered = agent.suggestions_for("conv-1", "secret")
    finally:
        await api.close()
    assert offered is None
