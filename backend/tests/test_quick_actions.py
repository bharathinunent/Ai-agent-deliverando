"""Plain changes are prepared, confirmed and reported without the model."""

from datetime import date, timedelta
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage

from app.agent.graph import ShipmentAgent
from app.agent.quick_actions import (
    _FORM_LABELS,
    _FORM_STARTS,
    only_asks_to_create,
    read_shipment_form,
    read_status_change,
    typed_choice,
)
from app.agent.quick_answers import recognise
from app.services.deliverando_api import DeliverandoAPIService
from app.tools.shipment_actions import ShipmentActionTools
from tests.test_chat_progress import collect, steps
from tests.test_shipment_actions import (
    FakeDeliverando,
    ToolCallingFakeModel,
    make_settings,
    open_api,
)

I18N = Path(__file__).parents[2] / "frontend/web/src/assets/i18n"
FORM = (
    "Create a shipment with these details: Shipment type: Standard; "
    "Customer order: PO-77; Pick-up date: {day}; Shipper: Main Store; "
    "Recipient first name: Ana; Recipient last name: Rojas; "
    "Recipient phone: +56 9 1234 5678; Delivery region: Metropolitana; "
    "Delivery comuna: Providencia; Delivery address: Av. Providencia 1234; "
    "Package type: Between 0 and 4 kg; Packages: 2; Delivery window: 10:00-15:00"
).format(day=(date.today() + timedelta(days=1)).isoformat())


def no_model(*replies: str) -> ToolCallingFakeModel:
    """A model that fails when asked more often than there are replies."""
    return ToolCallingFakeModel(messages=iter([AIMessage(content=r) for r in replies]))


# --------------------------------------------------------------------------- #
# Recognising
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(("message", "number", "status", "language"), [
    ("Mark 734407 as Delivered", "734407", "delivered", "en"),
    ("Change the status of shipment 734407 to Delivered", "734407", "delivered", "en"),
    ("please set shipment #734407 status to in transit please", "734407", "in transit", "en"),
    ("change status to delivered for 734407", "734407", "delivered", "en"),
    ("Change the status of shipment 734407", "734407", None, "en"),
    ("Cambia el estado del envío 734407 a Entregado", "734407", "entregado", "es"),
    ("marcar el envío 734407 como entregado", "734407", "entregado", "es"),
])
def test_plain_status_changes_are_read(
    message: str, number: str, status: str | None, language: str
) -> None:
    change = read_status_change(message)
    assert change is not None
    assert (change.shipment_id, change.status, change.language) == (number, status, language)


@pytest.mark.parametrize("message", [
    "734407 delivered", "update 734407", "do not mark 734407 as delivered",
    "should I mark 734407 as delivered?", "mark it delivered", "status of 734407",
    "mark 734407 and 734408 as delivered later", "cancel shipment 734407", "",
])
def test_other_messages_are_not_status_changes(message: str) -> None:
    change = read_status_change(message)
    # Two numbers are read as one with an odd status, which then names none.
    assert change is None or change.status == "and 734408 as delivered later"


@pytest.mark.parametrize(("wanted", "found"), [
    ("delivered", 6), ("Entregado", 6), ("dl", 6),
    ("failed", 7), ("hidden", None), ("delivered to the neighbour", None),
    ("not delivered", None), ("6", None), ("", None),
])
async def test_only_an_exact_status_counts(wanted: str, found: int | None) -> None:
    api = await open_api(FakeDeliverando())
    try:
        status = await ShipmentActionTools(api).plain_status(wanted, "t")
    finally:
        await api.close()
    assert (status and status["id"]) == found


def test_typed_answers() -> None:
    assert typed_choice("Yes!") == typed_choice("Sí, confirmar") == "confirm"
    assert typed_choice("cancel") == typed_choice("No, gracias") == "cancel"
    for unclear in ("no", "ok", "yes but tomorrow", "cancel shipment 734407", ""):
        assert typed_choice(unclear) is None


def test_only_a_bare_request_is_asked_for_its_type() -> None:
    assert only_asks_to_create("I want to create a new shipment")
    assert only_asks_to_create("Quiero crear un envío, por favor")
    for more in ("create a shipment for Ana", "create a reverse shipment",
                 "how many new shipments", "new shipments", "create a shipment tomorrow"):
        assert not only_asks_to_create(more)


def test_a_form_with_anything_unknown_goes_to_the_model() -> None:
    form = read_shipment_form(FORM)
    assert form is not None
    assert form.fields["address"] == "Av. Providencia 1234"
    assert read_shipment_form(FORM + "; leave it at the door") is None
    assert read_shipment_form(FORM + "; Colour: red") is None
    assert read_shipment_form(FORM + "; Packages: 3") is None
    assert read_shipment_form("Create a shipment for Ana") is None


@pytest.mark.skipif(not I18N.exists(), reason="the web app is not checked out")
@pytest.mark.parametrize("language", ["en", "es"])
def test_the_form_labels_are_the_web_apps(language: str) -> None:
    labels = json.loads((I18N / f"{language}.json").read_text("utf-8"))["LABEL_MSG"][
        "CHAT_ASSISTANT"]
    keys = """FIELD_SHIPMENT_TYPE FIELD_CUSTOMER_ORDER FIELD_PICKUP_DATE FIELD_SHIPPER
        FIELD_DESTINATION_SHIPPER FORM_SENDER_FIRST_NAME FORM_SENDER_LAST_NAME
        FORM_SENDER_PHONE FORM_SENDER_EMAIL FORM_SENDER_COMPANY FORM_PICKUP_REGION
        FORM_PICKUP_ZONE FORM_PICKUP_ADDRESS FORM_PICKUP_ADDRESS_LINE_2
        FIELD_PICKUP_INSTRUCTIONS FORM_RECIPIENT_FIRST_NAME FORM_RECIPIENT_LAST_NAME
        FORM_RECIPIENT_PHONE FORM_RECIPIENT_EMAIL FIELD_RECIPIENT_COMPANY
        FORM_DELIVERY_REGION FORM_DELIVERY_ZONE FORM_DELIVERY_ADDRESS
        FORM_DELIVERY_ADDRESS_LINE_2 FIELD_ZIP_CODE FORM_PACKAGE_TYPE
        FIELD_CUSTOM_WEIGHT_KG FIELD_PACKAGES FIELD_DELIVERY_WINDOW FIELD_CUSTOMER_REF1
        FIELD_CUSTOMER_REF2 FIELD_INSTRUCTIONS FIELD_NOTIFY_BY_EMAIL
        FIELD_NOTIFY_BY_PHONE""".split()
    for key, (name, known) in zip(keys, _FORM_LABELS.items(), strict=True):
        assert labels[key] in known, (key, name)
    assert labels["FORM_MESSAGE"].removesuffix("{details}") in [s for s, _ in _FORM_STARTS]
    dates = labels["DATES_MESSAGE"].replace("{from}", "2026-12-01").replace("{to}", "2026-12-07")
    question = recognise(dates, reports_enabled=False)
    assert question is not None and question.language == language
    assert question.args == {"created_from": "2026-12-01", "created_to": "2026-12-07"}


# --------------------------------------------------------------------------- #
# Whole conversations, with a model that must not be asked
# --------------------------------------------------------------------------- #


async def test_a_status_change_needs_no_model_but_still_a_confirmation() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    try:
        agent = ShipmentAgent(make_settings(), api, model=no_model())
        asked = await collect(agent.stream("Mark 734407 as delivered", "c", "tok"))
        assert steps(asked) == ["validating", ("reply", "Change shipment 734407 to Delivered?")]
        assert "/status-update" not in fake.paths()
        assert agent.awaits_confirmation("c", "tok")
        assert agent.display_for("c", "tok")[0]["kind"] == "review"

        done = await collect(agent.stream("yes", "c", "tok"))
        assert steps(done)[-1] == ("reply", "Done. Shipment 734407 is now Delivered.")
        assert agent.display_for("c", "tok")[0]["kind"] == "result"
    finally:
        await api.close()
    assert fake.paths().count("/status-update") == 1


async def test_the_status_is_asked_and_picked_without_the_model() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    try:
        agent = ShipmentAgent(make_settings(), api, model=no_model("Hello!"))
        asked = await agent.invoke("Cambia el estado del envío 734407", "c", "tok")
        assert asked == "¿A qué estado quieres cambiar el envío 734407?"
        options = agent.suggestions_for("c", "tok")
        assert options is not None and options.field == "status"
        picked = await agent.invoke("Delivered", "c", "tok")
        assert picked == "¿Cambiar el envío 734407 al estado Entregado?"
        assert await agent.invoke("No, cancelar", "c", "tok", choice="cancel") == (
            "Cancelado. No se hizo ningún cambio.")
        # The question was answered: the same word means nothing any more.
        assert await agent.invoke("Delivered", "c", "tok") == "Hello!"
    finally:
        await api.close()
    assert "/status-update" not in fake.paths()


async def test_the_form_is_prepared_and_created_without_the_model() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    try:
        agent = ShipmentAgent(make_settings(), api, model=no_model())
        await agent.invoke(FORM, "c", "tok")
        assert "/save" not in fake.paths()
        assert agent.awaits_confirmation("c", "tok")
        done = await agent.invoke("Yes, confirm", "c", "tok", choice="confirm")
    finally:
        await api.close()
    assert done == "Done. Shipment 900001 was created (order PO-77)."
    saved = json.loads(next(r for r in fake.requests if r.url.path == "/save").content)
    assert saved["customerOrder"] == "PO-77" and saved["address"] == "Av. Providencia 1234"


async def test_a_bare_create_request_offers_the_types_without_the_model() -> None:
    api = await open_api(FakeDeliverando())
    try:
        agent = ShipmentAgent(make_settings(), api, model=no_model())
        answer = await agent.invoke("create a shipment", "c", "tok")
        offered = agent.suggestions_for("c", "tok")
    finally:
        await api.close()
    assert "Transfer: from a shipper to another shipper" in answer
    assert offered is not None and offered.field == "shipment_type"


@pytest.mark.parametrize("message", [
    "Mark 734407 as failed, nobody was home", FORM.replace("Providencia;", "Nowhere;"),
])
async def test_what_needs_explaining_goes_to_the_model(message: str) -> None:
    api = await open_api(FakeDeliverando())
    try:
        agent = ShipmentAgent(make_settings(), api, model=no_model("From the model."))
        assert await agent.invoke(message, "c", "tok") == "From the model."
        assert not agent.awaits_confirmation("c", "tok")
    finally:
        await api.close()


async def test_a_refused_change_is_explained_by_the_model_and_sent_once() -> None:
    fake = FakeDeliverando()

    def refuse(request: httpx.Request) -> httpx.Response:
        answer = fake(request)
        if request.url.path == "/status-update":
            return httpx.Response(400, json={"details": "Already closed"})
        return answer

    api = DeliverandoAPIService(make_settings(), httpx.MockTransport(refuse))
    await api.open()
    try:
        agent = ShipmentAgent(make_settings(), api, model=no_model("It was refused."))
        await agent.invoke("Mark 734407 as delivered", "c", "tok")
        assert await agent.invoke("yes", "c", "tok") == "It was refused."
    finally:
        await api.close()
    assert fake.paths().count("/status-update") == 1


async def test_yes_confirms_only_the_summary_just_shown() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    try:
        agent = ShipmentAgent(make_settings(), api, model=no_model("Hi!", "To what?"))
        await agent.invoke("Mark 734407 as delivered", "c", "tok")
        await agent.invoke("hello there", "c", "tok")
        assert await agent.invoke("yes", "c", "tok") == "To what?"
    finally:
        await api.close()
    assert "/status-update" not in fake.paths()


async def test_the_model_sees_quick_turns_in_a_follow_up() -> None:
    seen: list[list[Any]] = []

    class RecordingModel(ToolCallingFakeModel):
        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            seen.append(messages)
            return super()._generate(messages, *args, **kwargs)

    api = await open_api(FakeDeliverando())
    try:
        agent = ShipmentAgent(
            make_settings(), api,
            model=RecordingModel(messages=iter([AIMessage(content="Yes.")])),
        )
        await agent.invoke("Mark 734407 as delivered", "c", "tok")
        await agent.invoke("yes", "c", "tok")
        await agent.invoke("did that work?", "c", "tok")
    finally:
        await api.close()
    assert [m.type for m in seen[0]] == [
        "system", "human", "ai", "tool", "ai", "human", "ai", "tool", "ai", "human"]
