from datetime import date
import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.agent.context import AgentRuntimeContext
from app.agent.graph import ShipmentAgent
from app.config import ConfigurationError, Settings
from app.main import create_app
from app.services.deliverando_api import (
    DeliverandoAPIService,
    DeliverandoTimeoutError,
    EndpointName,
    InvalidAPIResponseError,
)
from app.tools.shipment_tools import (
    ShipmentIdInput,
    ShipmentListInput,
    ShipmentTools,
    create_shipment_tools,
)


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "anthropic_api_key": "test-key",
        "claude_model": "test-model",
        "deliverando_api_url": "https://api.qa2.deliverando.cl",
        "angular_origin": "http://localhost:4200",
        "shipment_details_path": "/details",
        "shipment_list_path": "/shipments",
        "shipment_tracking_path": "/tracking",
        "shipment_status_options_path": "/statuses",
        "auth_validation_path": "/validate-token",
        "shipment_id_param": "id",
        "tracking_id_param": "shipmentId",
    }
    values.update(overrides)
    return Settings(**values)


def test_settings_require_all_required_environment_variables() -> None:
    with pytest.raises(ConfigurationError, match="ANTHROPIC_API_KEY"):
        Settings.from_environment({})
    with pytest.raises(ConfigurationError, match="ANTHROPIC_API_KEY"):
        Settings.from_environment(
            {
                "ANTHROPIC_API_KEY": "replace-with-key",
                "CLAUDE_MODEL": "claude-model",
                "DELIVERANDO_API_URL": "https://api.example.test",
                "ANGULAR_ORIGIN": "http://localhost:4200",
            }
        )


def test_groq_provider_needs_only_groq_key() -> None:
    settings = Settings.from_environment(
        {
            "LLM_PROVIDER": "groq",
            "GROQ_API_KEY": "gsk-test",
            "DELIVERANDO_API_URL": "https://api.qa2.deliverando.cl",
            "ANGULAR_ORIGIN": "http://localhost:4200",
        }
    )
    assert settings.llm_provider == "groq"
    assert settings.groq_model == "openai/gpt-oss-120b"
    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        Settings.from_environment(
            {
                "LLM_PROVIDER": "groq",
                "DELIVERANDO_API_URL": "https://api.qa2.deliverando.cl",
                "ANGULAR_ORIGIN": "http://localhost:4200",
            }
        )


def test_health_and_root_endpoints() -> None:
    with TestClient(create_app(make_settings())) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/").json()["status"] == "ok"
        assert client.get("/openapi.json").status_code == 200
        assert client.get("/docs").status_code == 200


def test_chat_requires_bearer_token() -> None:
    with TestClient(create_app(make_settings())) as client:
        response = client.post(
            "/api/chat",
            json={"message": "Status?", "conversation_id": "conversation-1"},
        )
    assert response.status_code == 401


def test_chat_validates_request_body_before_agent_call() -> None:
    app = create_app(
        make_settings(),
        deliverando_transport=httpx.MockTransport(lambda request: httpx.Response(204)),
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/chat",
            headers={"Authorization": "Bearer test-token"},
            json={"message": "  ", "conversation_id": "conversation-1"},
        )
    assert response.status_code == 422


def test_chat_token_is_checked_and_response_is_consistent() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(204)

    app = create_app(
        make_settings(),
        deliverando_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:

        async def fake_invoke(
            message: str, conversation_id: str, access_token: str, *, choice: Any = None
        ) -> str:
            assert message == "Status of DN12345?"
            assert conversation_id == "conversation-1"
            assert access_token == "test-token"
            return "Shipment status is available."

        app.state.agent.invoke = fake_invoke
        response = client.post(
            "/api/chat",
            headers={"Authorization": "Bearer test-token"},
            json={
                "message": "Status of DN12345?",
                "conversation_id": "conversation-1",
            },
        )
    assert response.status_code == 200
    assert response.json() == {
        "conversation_id": "conversation-1",
        "answer": "Shipment status is available.",
        "requires_confirmation": False,
    }
    assert requests[0].method == "GET"
    assert requests[0].url.path == "/validate-token"
    assert requests[0].headers["Authorization"] == "Bearer test-token"


def test_invalid_bearer_token_is_rejected_by_validation_endpoint() -> None:
    app = create_app(
        make_settings(),
        deliverando_transport=httpx.MockTransport(lambda request: httpx.Response(401)),
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/chat",
            headers={"Authorization": "Bearer invalid"},
            json={"message": "Show shipments", "conversation_id": "conversation-1"},
        )
    assert response.status_code == 401


def test_chat_skips_remote_validation_when_validation_path_is_unconfigured() -> None:
    app = create_app(
        make_settings(auth_validation_path=None),
        deliverando_transport=httpx.MockTransport(
            lambda request: pytest.fail("No validation request should be sent")
        ),
    )
    with TestClient(app) as client:

        async def fake_invoke(
            message: str, conversation_id: str, access_token: str, *, choice: Any = None
        ) -> str:
            assert access_token == "token"
            return "ok"

        app.state.agent.invoke = fake_invoke
        response = client.post(
            "/api/chat",
            headers={"Authorization": "Bearer token"},
            json={"message": "Show shipments", "conversation_id": "conversation-1"},
        )
    assert response.status_code == 200
    assert response.json()["answer"] == "ok"


def test_chat_still_requires_bearer_when_validation_path_is_unconfigured() -> None:
    app = create_app(make_settings(auth_validation_path=None))
    with TestClient(app) as client:
        response = client.post(
            "/api/chat",
            json={"message": "Show shipments", "conversation_id": "conversation-1"},
        )
    assert response.status_code == 401


async def _run_tools(handler: Any, call: Any) -> Any:
    api = DeliverandoAPIService(make_settings(), httpx.MockTransport(handler))
    await api.open()
    try:
        return await call(ShipmentTools(api), AgentRuntimeContext("user-token", api))
    finally:
        await api.close()


@pytest.mark.asyncio
async def test_shipment_status_tool_reads_shipment_info() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "shipmentId": 734407,
                "statuslabel": "Delivered",
                "deliverAttempts": 1,
                "recpNotificationEmail": "not-needed@example.com",
                "failedCode": None,
            },
        )

    result = await _run_tools(
        handler, lambda tools, ctx: tools.get_shipment_status("734407", ctx)
    )
    assert result == {
        "ok": True,
        "data": {"shipmentId": 734407, "statuslabel": "Delivered", "deliverAttempts": 1},
    }
    assert requests[0].method == "GET"
    assert requests[0].url.path == "/details"
    assert str(requests[0].url.params) == "id=734407"
    assert requests[0].headers["Authorization"] == "Bearer user-token"


@pytest.mark.asyncio
async def test_shipment_status_falls_back_to_status_options_for_label() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/statuses":
            return httpx.Response(200, json=[{"id": 5, "enUS": "In transit"}])
        return httpx.Response(200, json={"shipmentId": 734407, "status": 5})

    result = await _run_tools(
        handler, lambda tools, ctx: tools.get_shipment_status("734407", ctx)
    )
    assert result["data"]["statuslabel"] == "In transit"


@pytest.mark.asyncio
async def test_shipment_status_reports_missing_shipment() -> None:
    result = await _run_tools(
        lambda request: httpx.Response(200, content=b""),
        lambda tools, ctx: tools.get_shipment_status("999", ctx),
    )
    assert result == {"ok": False, "error": "Shipment 999 was not found."}


@pytest.mark.asyncio
async def test_shipment_details_tool_drops_empty_fields() -> None:
    result = await _run_tools(
        lambda request: httpx.Response(
            200, json={"shipmentId": 734407, "volume": None, "addressCity": "Santiago"}
        ),
        lambda tools, ctx: tools.get_shipment_details("734407", ctx),
    )
    assert result["data"] == {"shipmentId": 734407, "addressCity": "Santiago"}


@pytest.mark.asyncio
async def test_shipment_list_tool_posts_web_app_filter_body() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/statuses":
            return httpx.Response(200, json=[{"id": 7, "enUS": "Delivered"}])
        return httpx.Response(
            200,
            json={
                "totalCount": 1,
                "shipments": [{"shipmentId": 1, "statusEn": "Delivered", "flowId": 3}],
            },
        )

    filters = ShipmentListInput(
        status="delivered", created_from=date(2026, 11, 1), page=2, page_size=10
    )
    result = await _run_tools(
        handler, lambda tools, ctx: tools.get_shipment_list(filters, ctx)
    )
    assert result["data"] == {
        "totalCount": 1,
        "returned": 1,
        "shipments": [{"shipmentId": 1, "statusEn": "Delivered"}],
    }
    search = requests[-1]
    assert search.method == "POST"
    assert search.url.path == "/shipments"
    body = json.loads(search.read())
    assert body["status"] == 7
    assert body["createdDateFilterFrom"] == "01 Nov 2026"
    assert body["startIndex"] == 10
    assert body["maxResults"] == 10


@pytest.mark.asyncio
async def test_shipment_list_rejects_unknown_status() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/statuses":
            return httpx.Response(200, json=[{"id": 7, "enUS": "Delivered"}])
        pytest.fail("No search should be sent")

    filters = ShipmentListInput(status="teleported")
    result = await _run_tools(
        handler, lambda tools, ctx: tools.get_shipment_list(filters, ctx)
    )
    assert result["ok"] is False


@pytest.mark.asyncio
async def test_tracking_history_tool_uses_history_parameter() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200, json=[{"statusEn": "Created", "updatedDateString": "01 Nov", "revId": 9}]
        )

    result = await _run_tools(
        handler, lambda tools, ctx: tools.get_shipment_tracking_history("734407", ctx)
    )
    assert result["data"] == {
        "shipmentId": "734407",
        "events": [{"statusEn": "Created", "updatedDateString": "01 Nov"}],
    }
    assert requests[0].url.path == "/tracking"
    assert str(requests[0].url.params) == "shipmentId=734407"


@pytest.mark.asyncio
async def test_latest_shipments_sorts_by_newest_shipment() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"totalCount": 0, "shipments": []})

    await _run_tools(handler, lambda tools, ctx: tools.get_latest_shipments(5, ctx))
    body = json.loads(requests[0].read())
    assert requests[0].method == "POST"
    assert body["maxResults"] == 5
    assert body["sortColumn"] == "shipmentId"
    assert body["sortOrder"] == -1


@pytest.mark.asyncio
async def test_post_is_refused_for_non_search_endpoints() -> None:
    api = DeliverandoAPIService(make_settings())
    with pytest.raises(ValueError):
        await api.search(EndpointName.SHIPMENT_DETAILS, "token", {})


def test_shipment_id_must_be_numeric() -> None:
    assert ShipmentIdInput(shipment_id=" #734407 ").shipment_id == "734407"
    with pytest.raises(ValueError):
        ShipmentIdInput(shipment_id="DN12345")


@pytest.mark.asyncio
async def test_timeout_is_reported_without_request_credentials() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    api = DeliverandoAPIService(make_settings(), httpx.MockTransport(handler))
    await api.open()
    try:
        with pytest.raises(DeliverandoTimeoutError):
            await api.get(EndpointName.SHIPMENT_DETAILS, "secret-token", {})
    finally:
        await api.close()


@pytest.mark.asyncio
async def test_invalid_json_response_is_reported() -> None:
    api = DeliverandoAPIService(
        make_settings(),
        httpx.MockTransport(lambda request: httpx.Response(200, content=b"not-json")),
    )
    await api.open()
    try:
        with pytest.raises(InvalidAPIResponseError):
            await api.get(EndpointName.SHIPMENT_DETAILS, "token", {})
    finally:
        await api.close()


@pytest.mark.asyncio
async def test_unauthorized_deliverando_response_is_not_hidden() -> None:
    api = DeliverandoAPIService(
        make_settings(),
        httpx.MockTransport(lambda request: httpx.Response(401)),
    )
    await api.open()
    try:
        result = await ShipmentTools(api).get_shipment_status(
            "734407", AgentRuntimeContext("user-token", api)
        )
    finally:
        await api.close()
    assert result == {
        "ok": False,
        "error": "Deliverando rejected the access token.",
    }


@pytest.mark.asyncio
async def test_unconfigured_query_parameter_is_not_assumed() -> None:
    api = DeliverandoAPIService(
        make_settings(shipment_id_param=None),
        httpx.MockTransport(lambda request: pytest.fail("No request should be sent")),
    )
    await api.open()
    try:
        result = await ShipmentTools(api).get_shipment_status(
            "734407", AgentRuntimeContext("user-token", api)
        )
    finally:
        await api.close()
    assert result["ok"] is False
    assert "query parameter" in result["error"]


def test_tool_schemas_exclude_authentication_context_and_write_operations() -> None:
    tools = create_shipment_tools(DeliverandoAPIService(make_settings()))
    assert {shipment_tool.name for shipment_tool in tools} == {
        "get_shipment_status",
        "get_shipment_details",
        "get_shipment_list",
        "get_shipment_tracking_history",
        "get_latest_shipments",
    }
    for shipment_tool in tools:
        schema = shipment_tool.args_schema.model_json_schema()
        assert "runtime" not in schema.get("properties", {})
        assert "access_token" not in schema.get("properties", {})
        assert "method" not in schema.get("properties", {})


def test_list_input_rejects_reversed_date_range() -> None:
    with pytest.raises(ValueError, match="created_from"):
        ShipmentListInput(
            created_from=date(2026, 11, 2),
            created_to=date(2026, 11, 1),
        )


@pytest.mark.asyncio
async def test_agent_executes_selected_read_only_tool_with_runtime_token() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200, json={"shipmentId": 734407, "statuslabel": "In transit"}
        )

    api = DeliverandoAPIService(make_settings(), httpx.MockTransport(handler))
    await api.open()

    class ToolCallingFakeModel(GenericFakeChatModel):
        def bind_tools(
            self, tools: Any, *, tool_choice: Any = None, **kwargs: Any
        ) -> Any:
            return self

    model = ToolCallingFakeModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_shipment_status",
                            "args": {"shipment_id": "734407"},
                            "id": "status-call",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="The API reports that it is in transit."),
            ]
        )
    )
    try:
        agent = ShipmentAgent(make_settings(), api, model=model)
        answer = await agent.invoke("Any news about 734407?", "conversation-1", "secret")
    finally:
        await api.close()
    assert answer == "The API reports that it is in transit."
    assert requests[0].method == "GET"
    assert requests[0].url.path == "/details"
    assert requests[0].headers["Authorization"] == "Bearer secret"


@pytest.mark.asyncio
async def test_conversation_checkpoint_isolated_by_authenticated_token() -> None:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.outputs import ChatGeneration, ChatResult
    from pydantic import PrivateAttr

    class RecordingModel(BaseChatModel):
        _recorded_messages: list[list[Any]] = PrivateAttr(default_factory=list)

        @property
        def _llm_type(self) -> str:
            return "recording-test-model"

        def _generate(
            self,
            messages: list[Any],
            stop: Any = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> Any:
            self._recorded_messages.append(messages)
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(content="Shipment assistant reply.")
                    )
                ]
            )

        def bind_tools(
            self, tools: Any, *, tool_choice: Any = None, **kwargs: Any
        ) -> Any:
            return self

    api = DeliverandoAPIService(
        make_settings(),
        httpx.MockTransport(lambda request: httpx.Response(200, json={})),
    )
    await api.open()
    try:
        model = RecordingModel()
        agent = ShipmentAgent(make_settings(), api, model=model)
        await agent.invoke("Show shipment DN12345", "same-conversation", "user-one")
        await agent.invoke("What is its status?", "same-conversation", "user-one")
        await agent.invoke("What is its status?", "same-conversation", "user-two")
    finally:
        await api.close()

    second_turn_text = [message.content for message in model._recorded_messages[1]]
    third_turn_text = [message.content for message in model._recorded_messages[2]]
    assert "Show shipment DN12345" in second_turn_text
    assert "Show shipment DN12345" not in third_turn_text
    assert "user-one" not in str(model._recorded_messages)


def test_login_forwards_credentials_and_returns_deliverando_response() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["url"] = str(request.url)
        seen["body"] = request.read()
        return httpx.Response(200, json={"token": "abc"})

    settings = make_settings(login_path="/ex-api/authenticate")
    with TestClient(create_app(settings, httpx.MockTransport(handler))) as client:
        response = client.post(
            "/api/auth/login",
            json={"email": "user@example.test", "password": "secret"},
        )
    assert response.status_code == 200
    assert response.json() == {"token": "abc"}
    assert seen["method"] == "POST"
    assert seen["url"] == "https://api.qa2.deliverando.cl/ex-api/authenticate"
    assert b'"deviceType":"w"' in seen["body"].replace(b" ", b"")


def test_login_passes_through_rejection_status() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(401, json={"title": "bad.credentials"})
    )
    settings = make_settings(login_path="/ex-api/authenticate")
    with TestClient(create_app(settings, transport)) as client:
        response = client.post(
            "/api/auth/login",
            json={"email": "user@example.test", "password": "wrong"},
        )
    assert response.status_code == 401


def test_login_unconfigured_returns_503() -> None:
    with TestClient(create_app(make_settings())) as client:
        response = client.post(
            "/api/auth/login",
            json={"email": "user@example.test", "password": "secret"},
        )
    assert response.status_code == 503
