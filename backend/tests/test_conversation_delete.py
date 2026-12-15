"""Deleting a conversation from the chat history forgets it on the server."""

from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.agent.graph import ShipmentAgent, _thread_id
from app.main import create_app
from app.services.deliverando_api import DeliverandoAPIService
from tests.test_backend import make_settings
from tests.test_shipment_actions import ToolCallingFakeModel


def _replies() -> Any:
    while True:
        yield AIMessage(content="Shipment assistant reply.")


async def _messages(agent: ShipmentAgent, conversation_id: str, token: str) -> list[Any]:
    state = await agent._graph.aget_state(
        {"configurable": {"thread_id": _thread_id(conversation_id, token)}}
    )
    return list(state.values.get("messages", []))


@pytest.mark.asyncio
async def test_forget_conversation_drops_only_that_users_conversation() -> None:
    api = DeliverandoAPIService(
        make_settings(),
        httpx.MockTransport(lambda request: httpx.Response(200, json={})),
    )
    await api.open()
    try:
        agent = ShipmentAgent(
            make_settings(), api, model=ToolCallingFakeModel(messages=_replies())
        )
        await agent.invoke("Show shipment DN12345", "conv-1", "user-one")
        await agent.invoke("Show shipment DN12345", "conv-2", "user-one")
        await agent.invoke("Show shipment DN12345", "conv-1", "user-two")

        await agent.forget_conversation("conv-1", "user-one")

        assert await _messages(agent, "conv-1", "user-one") == []
        assert await _messages(agent, "conv-2", "user-one")
        assert await _messages(agent, "conv-1", "user-two")
        # Forgetting again, or an unknown conversation, is harmless.
        await agent.forget_conversation("conv-1", "user-one")
        await agent.forget_conversation("never-existed", "user-one")
    finally:
        await api.close()


def test_delete_endpoint_requires_bearer_token() -> None:
    with TestClient(create_app(make_settings(auth_validation_path=None))) as client:
        response = client.delete("/api/chat/conversations/conv-1")
    assert response.status_code == 401


def test_delete_endpoint_forgets_the_callers_conversation() -> None:
    app = create_app(make_settings(auth_validation_path=None))
    forgotten: list[tuple[str, str]] = []
    with TestClient(app) as client:

        async def fake_forget(conversation_id: str, access_token: str) -> None:
            forgotten.append((conversation_id, access_token))

        app.state.agent.forget_conversation = fake_forget
        response = client.delete(
            "/api/chat/conversations/conv-1",
            headers={"Authorization": "Bearer token"},
        )
    assert response.status_code == 204
    assert response.content == b""
    assert forgotten == [("conv-1", "token")]


def test_delete_endpoint_is_allowed_by_cors() -> None:
    with TestClient(create_app(make_settings(auth_validation_path=None))) as client:
        response = client.options(
            "/api/chat/conversations/conv-1",
            headers={
                "Origin": "http://localhost:4200",
                "Access-Control-Request-Method": "DELETE",
                "Access-Control-Request-Headers": "Authorization",
            },
        )
    assert response.status_code == 200
    assert "DELETE" in response.headers["access-control-allow-methods"]
