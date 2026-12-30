import asyncio
from collections.abc import AsyncIterator, Iterator
import json
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest
from langchain_core.messages import AIMessage

from app.agent.graph import AgentExecutionError, ShipmentAgent
from app.agent.progress import Progress, Reply, run_detached
from app.main import create_app
from app.services.shipment_sheet import ShipmentSheet
from tests.test_shipment_actions import (
    FakeDeliverando,
    ToolCallingFakeModel,
    make_settings,
    open_api,
    tool_call,
)
from tests.test_shipment_upload import HEADERS, sheet_of, shipment_row, xlsx


def steps(events: list[Progress | Reply]) -> list[Any]:
    def describe(event: Progress | Reply) -> Any:
        if isinstance(event, Reply):
            return ("reply", event.answer)
        if event.total is not None:
            return (event.step, event.done, event.total)
        return event.step

    return [describe(event) for event in events]


async def collect(stream: AsyncIterator[Progress | Reply]) -> list[Progress | Reply]:
    return [event async for event in stream]


# --------------------------------------------------------------------------- #
# Steps come from what the agent really does
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_lookup_reports_each_step_then_the_reply() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    model = ToolCallingFakeModel(messages=iter([
        tool_call("get_shipment_details", {"shipment_id": "734407"}, "d1"),
        AIMessage(content="Shipment 734407 is **Created**."),
    ]))
    try:
        agent = ShipmentAgent(make_settings(), api, model=model)
        events = await collect(agent.stream("Any news about 734407?", "conv-1", "secret"))
    finally:
        await api.close()

    assert steps(events) == [
        "understanding",
        "fetching_details",
        "preparing_answer",
        ("reply", "Shipment 734407 is Created."),
    ]


@pytest.mark.asyncio
async def test_a_plain_answer_only_reports_understanding() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)
    model = ToolCallingFakeModel(messages=iter([AIMessage(content="Hello!")]))
    try:
        agent = ShipmentAgent(make_settings(), api, model=model)
        events = await collect(agent.stream("hi", "conv-1", "secret"))
    finally:
        await api.close()

    assert steps(events) == ["understanding", ("reply", "Hello!")]


@pytest.mark.asyncio
async def test_bulk_upload_reports_validation_then_creation_row_by_row() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)

    def replies() -> Iterator[AIMessage]:
        yield tool_call("prepare_shipments_from_upload", {}, "p1")
        yield AIMessage(content="3 shipments are ready. Shall I create them?")
        confirmation_id = next(iter(agent._pending_actions._actions))
        yield tool_call("confirm_shipment_action", {"confirmation_id": confirmation_id}, "c1")
        yield AIMessage(content="Created 3 shipments.")

    sheet = sheet_of(shipment_row("P1"), shipment_row("P2"), shipment_row("P3"))
    try:
        agent = ShipmentAgent(
            make_settings(), api, model=ToolCallingFakeModel(messages=replies())
        )
        prepared = await collect(agent.stream("create these", "conv-1", "secret", sheet=sheet))
        created = await collect(agent.stream("yes, that is right", "conv-1", "secret"))
    finally:
        await api.close()

    assert steps(prepared) == [
        "reading_file",
        "understanding",
        "validating",
        "preparing_answer",
        ("reply", "3 shipments are ready. Shall I create them?"),
    ]
    assert steps(created) == [
        "understanding",
        ("creating_shipments", 0, 3),
        ("creating_shipments", 1, 3),
        ("creating_shipments", 2, 3),
        ("creating_shipments", 3, 3),
        "preparing_answer",
        ("reply", "Created 3 shipments."),
    ]
    assert fake.paths().count("/save") == 3


@pytest.mark.asyncio
async def test_a_confirmed_status_change_reports_updating() -> None:
    fake = FakeDeliverando()
    api = await open_api(fake)

    def replies() -> Iterator[AIMessage]:
        yield tool_call(
            "prepare_shipment_status_update",
            {"shipment_id": "734407", "status": "Delivered"}, "p1",
        )
        yield AIMessage(content="Shall I mark 734407 as Delivered?")
        confirmation_id = next(iter(agent._pending_actions._actions))
        yield tool_call("confirm_shipment_action", {"confirmation_id": confirmation_id}, "c1")
        yield AIMessage(content="Done.")

    try:
        agent = ShipmentAgent(
            make_settings(), api, model=ToolCallingFakeModel(messages=replies())
        )
        await collect(agent.stream("Mark 734407 delivered, it was handed over", "conv-1", "secret"))
        confirmed = await collect(agent.stream("yes, that is right", "conv-1", "secret"))
    finally:
        await api.close()

    assert steps(confirmed) == [
        "understanding", "updating_status", "preparing_answer", ("reply", "Done."),
    ]


@pytest.mark.asyncio
async def test_a_run_keeps_going_when_the_reader_leaves() -> None:
    finished = asyncio.Event()

    async def work() -> AsyncIterator[int]:
        yield 1
        await asyncio.sleep(0.01)
        yield 2
        finished.set()

    reader = run_detached(work())
    assert await anext(reader) == 1
    await reader.aclose()
    await asyncio.wait_for(finished.wait(), timeout=1)


@pytest.mark.asyncio
async def test_a_failed_run_raises_to_the_reader() -> None:
    async def work() -> AsyncIterator[int]:
        yield 1
        raise AgentExecutionError("boom")

    with pytest.raises(AgentExecutionError):
        [item async for item in run_detached(work())]


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #


def stream_app(**settings: Any) -> Any:
    return create_app(
        make_settings(**settings),
        deliverando_transport=httpx.MockTransport(lambda _: httpx.Response(204)),
    )


def lines(response: httpx.Response) -> list[dict[str, Any]]:
    return [json.loads(line) for line in response.text.splitlines() if line]


def test_chat_stream_sends_status_lines_then_the_answer() -> None:
    app = stream_app()
    with TestClient(app) as client:

        async def fake_stream(
            message: str, conversation_id: str, access_token: str, **_: Any
        ) -> AsyncIterator[Progress | Reply]:
            assert (message, access_token) == ("Where is 1?", "test-token")
            yield Progress("understanding")
            yield Progress("creating_shipments", 1, 2)
            yield Reply("Shall I create it?")

        app.state.agent.stream = fake_stream
        app.state.agent.awaits_confirmation = lambda *_: True
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": "Bearer test-token"},
            json={"message": "Where is 1?", "conversation_id": "conversation-1"},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    assert lines(response) == [
        {"type": "status", "step": "understanding"},
        {"type": "status", "step": "creating_shipments", "done": 1, "total": 2},
        {"type": "answer", "conversation_id": "conversation-1",
         "answer": "Shall I create it?", "requires_confirmation": True},
    ]


def test_chat_stream_ends_with_an_error_line_when_the_agent_fails() -> None:
    app = stream_app()
    with TestClient(app) as client:

        async def failing_stream(*_: Any, **__: Any) -> AsyncIterator[Progress | Reply]:
            yield Progress("understanding")
            raise AgentExecutionError("The assistant could not complete the request.")

        app.state.agent.stream = failing_stream
        response = client.post(
            "/api/chat/stream",
            headers={"Authorization": "Bearer test-token"},
            json={"message": "hi", "conversation_id": "conversation-1"},
        )

    assert response.status_code == 200
    assert lines(response) == [
        {"type": "status", "step": "understanding"},
        {"type": "error", "message": "The assistant could not complete the request."},
    ]


def test_upload_stream_passes_the_sheet_and_streams() -> None:
    app = stream_app()
    seen: dict[str, Any] = {}
    with TestClient(app) as client:

        async def fake_stream(
            message: str, conversation_id: str, access_token: str,
            sheet: ShipmentSheet | None = None,
        ) -> AsyncIterator[Progress | Reply]:
            seen.update(message=message, rows=len(sheet.rows) if sheet else 0)
            yield Progress("reading_file")
            yield Reply("2 shipments are ready.")

        app.state.agent.stream = fake_stream
        app.state.agent.awaits_confirmation = lambda *_: False
        response = client.post(
            "/api/chat/upload/stream",
            headers={"Authorization": "Bearer test-token"},
            data={"conversation_id": "conversation-1", "message": "tomorrow"},
            files={"file": ("s.xlsx", xlsx([HEADERS, shipment_row("F1"), shipment_row("F2")]))},
        )

    assert response.status_code == 200
    assert [line["type"] for line in lines(response)] == ["status", "answer"]
    assert seen == {"message": "tomorrow", "rows": 2}


def test_upload_stream_refuses_a_bad_file_before_streaming() -> None:
    with TestClient(stream_app()) as client:
        response = client.post(
            "/api/chat/upload/stream",
            headers={"Authorization": "Bearer test-token"},
            data={"conversation_id": "conversation-1"},
            files={"file": ("notes.txt", b"hi")},
        )
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "unsupported"


def test_chat_stream_requires_bearer_token() -> None:
    with TestClient(stream_app()) as client:
        response = client.post(
            "/api/chat/stream",
            json={"message": "hi", "conversation_id": "conversation-1"},
        )
    assert response.status_code == 401
