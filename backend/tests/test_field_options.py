"""The lists the new shipment form offers: types, shippers, regions and zones."""

from typing import Any

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.deliverando_api import DeliverandoAPIError, DeliverandoUnauthorizedError
from app.tools.shipment_actions import FieldOptionsInput
from tests.test_backend import make_settings

AUTH = {"Authorization": "Bearer user-token"}


def _app(**overrides: Any) -> Any:
    return create_app(
        make_settings(auth_validation_path=None, shipment_create_path="/create", **overrides)
    )


def _fake_options(app: Any, result: Any, calls: list[tuple[FieldOptionsInput, str]]) -> None:
    async def option_values(request: FieldOptionsInput, token: str) -> Any:
        calls.append((request, token))
        if isinstance(result, Exception):
            raise result
        return result

    app.state.shipment_options.option_values = option_values


def test_requires_bearer_token() -> None:
    with TestClient(_app()) as client:
        response = client.get("/api/chat/field-options", params={"field": "state"})
    assert response.status_code == 401


def test_refused_when_creation_is_not_configured() -> None:
    app = create_app(make_settings(auth_validation_path=None))
    with TestClient(app) as client:
        response = client.get("/api/chat/field-options", params={"field": "state"}, headers=AUTH)
    assert response.status_code == 403


def test_rejects_fields_the_form_does_not_use() -> None:
    with TestClient(_app()) as client:
        response = client.get("/api/chat/field-options", params={"field": "status"}, headers=AUTH)
    assert response.status_code == 422


def test_returns_the_options_read_with_the_users_token() -> None:
    app = _app()
    calls: list[tuple[FieldOptionsInput, str]] = []
    with TestClient(app) as client:
        _fake_options(app, ["Las Condes", "Providencia"], calls)
        response = client.get(
            "/api/chat/field-options",
            params={"field": "zone", "state": "Metropolitana"},
            headers=AUTH,
        )
    assert response.status_code == 200
    assert response.json() == {"field": "zone", "options": ["Las Condes", "Providencia"]}
    request, token = calls[0]
    assert (request.field, request.state, token) == ("zone", "Metropolitana", "user-token")


def test_a_list_that_cannot_be_built_comes_back_empty_with_the_reason() -> None:
    app = _app()
    with TestClient(app) as client:
        _fake_options(app, {"ok": False, "error": "Unknown region"}, [])
        response = client.get(
            "/api/chat/field-options", params={"field": "zone", "state": "Nowhere"}, headers=AUTH
        )
    assert response.json() == {"field": "zone", "options": [], "error": "Unknown region"}


def test_an_unreachable_deliverando_gives_an_empty_list() -> None:
    app = _app()
    with TestClient(app) as client:
        _fake_options(app, DeliverandoAPIError("down"), [])
        response = client.get("/api/chat/field-options", params={"field": "state"}, headers=AUTH)
    assert response.status_code == 200
    assert response.json()["options"] == []


def test_an_expired_session_is_a_401() -> None:
    app = _app()
    with TestClient(app) as client:
        _fake_options(app, DeliverandoUnauthorizedError("expired"), [])
        response = client.get("/api/chat/field-options", params={"field": "state"}, headers=AUTH)
    assert response.status_code == 401
