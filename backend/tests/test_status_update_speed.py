"""A status change is quick: lookups run together, lists are reused, and the
Confirm button skips the model's decision step."""

import asyncio
from collections.abc import Iterator

import httpx
import pytest
from langchain_core.messages import AIMessage

from app.agent.context import AgentRuntimeContext
from app.agent.graph import ShipmentAgent, _thread_id
from app.agent.pending_actions import PendingActionStore
from app.services.deliverando_api import DeliverandoAPIService
from app.tools.shipment_actions import ShipmentActionTools, StatusUpdateInput
from tests.test_chat_progress import collect, steps
from tests.test_shipment_actions import (
    FakeDeliverando,
    ToolCallingFakeModel,
    context,
    make_settings,
    open_api,
    tool_call,
)

FAILED = {"shipment_id": "734407", "status": "failed", "reason": "nobody home"}


# --------------------------------------------------------------------------- #
# Lookups
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_status_lists_are_read_once_and_reused() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    tools = ShipmentActionTools(api)
    store = PendingActionStore()
    try:
        for turn in ("t1", "t2", "t3"):
            prepared = await tools.prepare_status_update(
                StatusUpdateInput(**FAILED), context(api, store, turn)
            )
            assert prepared["ok"] is True
            assert prepared["summary"]["reason"] == "Nobody home"
    finally:
        await api.close()

    paths = fake.paths()
    assert paths.count("/details") == 3  # the shipment itself is always fresh
    assert paths.count("/update-statuses") == 1
    assert paths.count("/failed-codes") == 1


@pytest.mark.asyncio
async def test_cached_lists_are_kept_per_access_token() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    tools = ShipmentActionTools(api)
    store = PendingActionStore()
    try:
        for token in ("token-a", "token-b"):
            ctx = AgentRuntimeContext(
                token, api, thread_id=token, turn_id="t1", pending_actions=store
            )
            await tools.prepare_status_update(StatusUpdateInput(**FAILED), ctx)
    finally:
        await api.close()

    assert fake.paths().count("/update-statuses") == 2


@pytest.mark.asyncio
async def test_shipment_and_lists_are_read_at_the_same_time() -> None:
    in_flight = 0
    most = 0

    async def slow(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, most
        in_flight += 1
        most = max(most, in_flight)
        await asyncio.sleep(0.05)
        in_flight -= 1
        return FakeDeliverando()(request)

    api = DeliverandoAPIService(make_settings(), httpx.MockTransport(slow))
    await api.open()
    try:
        prepared = await ShipmentActionTools(api).prepare_status_update(
            StatusUpdateInput(**FAILED),
            context(api, PendingActionStore(), "t1"),
        )
    finally:
        await api.close()

    assert prepared["ok"] is True
    # Shipment, statuses, cancel codes and failed codes all at once.
    assert most == 4


@pytest.mark.asyncio
async def test_missing_shipment_is_still_reported_as_not_found() -> None:
    def no_shipment(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/details":
            return httpx.Response(404)
        return FakeDeliverando()(request)

    api = DeliverandoAPIService(make_settings(), httpx.MockTransport(no_shipment))
    await api.open()
    try:
        result = await ShipmentActionTools(api).prepare_status_update(
            StatusUpdateInput(shipment_id="1", status="delivered"),
            context(api, PendingActionStore(), "t1"),
        )
    finally:
        await api.close()

    assert result == {"ok": False, "error": "Shipment 1 was not found."}


# --------------------------------------------------------------------------- #
# Confirm / Cancel buttons
# --------------------------------------------------------------------------- #


def prepare_then(*after: AIMessage) -> Iterator[AIMessage]:
    yield tool_call(
        "prepare_shipment_status_update",
        {"shipment_id": "734407", "status": "delivered"},
        "p1",
    )
    yield AIMessage(content="Change 734407 to Delivered? yes / no")
    yield from after


@pytest.mark.asyncio
async def test_confirm_button_sends_the_change_without_asking_the_model() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    # The model is not asked to call confirm_shipment_action: its next
    # message is the final report, written after the update has been sent.
    model = ToolCallingFakeModel(
        messages=prepare_then(AIMessage(content="Shipment 734407 is now Delivered."))
    )
    try:
        agent = ShipmentAgent(make_settings(), api, model=model)
        await collect(agent.stream("Mark 734407 delivered", "conv-1", "secret"))
        assert agent.awaits_confirmation("conv-1", "secret")
        events = await collect(
            agent.stream("Yes, confirm", "conv-1", "secret", choice="confirm")
        )
    finally:
        await api.close()

    assert steps(events) == [
        "updating_status",
        "preparing_answer",
        ("reply", "Shipment 734407 is now Delivered."),
    ]
    assert fake.paths().count("/status-update") == 1
    assert not agent.awaits_confirmation("conv-1", "secret")
    # The conversation history shows the confirmation like a normal turn.
    state = await agent._graph.aget_state({"configurable": {"thread_id": _thread_id("conv-1", "secret")}})
    kinds = [type(m).__name__ for m in state.values["messages"]]
    assert kinds[-4:] == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]


@pytest.mark.asyncio
async def test_confirm_button_is_sent_once_even_if_pressed_twice() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    model = ToolCallingFakeModel(
        messages=prepare_then(
            AIMessage(content="Done."),
            AIMessage(content="There is nothing waiting for confirmation."),
        )
    )
    try:
        agent = ShipmentAgent(make_settings(), api, model=model)
        await collect(agent.stream("Mark 734407 delivered", "conv-1", "secret"))
        await collect(agent.stream("Yes", "conv-1", "secret", choice="confirm"))
        second = await collect(agent.stream("Yes", "conv-1", "secret", choice="confirm"))
    finally:
        await api.close()

    assert fake.paths().count("/status-update") == 1
    # Nothing left to confirm: the model answers the message as usual.
    assert steps(second) == [
        "understanding",
        ("reply", "There is nothing waiting for confirmation."),
    ]


@pytest.mark.asyncio
async def test_confirm_button_only_confirms_the_summary_just_shown() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    model = ToolCallingFakeModel(
        messages=prepare_then(
            AIMessage(content="It is Created."),
            AIMessage(content="What would you like to confirm?"),
        )
    )
    try:
        agent = ShipmentAgent(make_settings(), api, model=model)
        await collect(agent.stream("Mark 734407 delivered", "conv-1", "secret"))
        await collect(agent.stream("what is its status now?", "conv-1", "secret"))
        await collect(agent.stream("Yes", "conv-1", "secret", choice="confirm"))
    finally:
        await api.close()

    assert "/status-update" not in fake.paths()


@pytest.mark.asyncio
async def test_cancel_button_drops_the_prepared_change() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)

    prepared: list[str] = []

    def replies() -> Iterator[AIMessage]:
        yield from prepare_then()
        confirmation_id = prepared[0]
        # Even if the model tried to confirm after a Cancel, nothing is sent.
        yield tool_call("confirm_shipment_action", {"confirmation_id": confirmation_id}, "c1")
        yield AIMessage(content="Cancelled; nothing was changed.")

    try:
        agent = ShipmentAgent(
            make_settings(), api, model=ToolCallingFakeModel(messages=replies())
        )
        await collect(agent.stream("Mark 734407 delivered", "conv-1", "secret"))
        prepared.extend(agent._pending_actions._actions)
        events = await collect(
            agent.stream("No, cancel", "conv-1", "secret", choice="cancel")
        )
    finally:
        await api.close()

    assert steps(events)[-1] == ("reply", "Cancelled; nothing was changed.")
    assert "/status-update" not in fake.paths()
    assert agent._pending_actions._actions == {}


