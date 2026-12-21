"""Chat endpoint and fail-closed bearer authentication dependency."""

from collections.abc import AsyncIterator
import json
import logging
from typing import Annotated, Any, Literal

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Path,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.agent.graph import AgentExecutionError, ShipmentAgent
from app.agent.progress import Progress, Reply, run_detached
from app.models.chat_models import (
    ChatRequest,
    ChatResponse,
    DisplayBlockModel,
    SuggestedOptionModel,
    SuggestionsModel,
)
from app.services.deliverando_api import (
    DeliverandoAPIError,
    DeliverandoForbiddenError,
    DeliverandoUnauthorizedError,
)
from app.tools.shipment_actions import FieldOptionsInput
from app.services.shipment_sheet import (
    MAX_FILE_BYTES,
    XLSX_MEDIA_TYPE,
    SheetError,
    ShipmentSheet,
    build_template,
    read_shipment_sheet,
)

logger = logging.getLogger(__name__)
router = APIRouter()
bearer_scheme = HTTPBearer(auto_error=False)


async def require_authenticated_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Bearer authentication is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    api_service = request.app.state.deliverando_api
    if api_service.settings.auth_validation_path is None:
        # No dedicated validation endpoint is configured: the token is forwarded
        # as-is, and every Deliverando call the agent makes rejects it if invalid.
        return credentials.credentials

    try:
        await api_service.validate_bearer_token(
            credentials.credentials
        )
    except DeliverandoUnauthorizedError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="The supplied access token is invalid or expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except DeliverandoForbiddenError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="The supplied access token does not have permission.",
        ) from exc
    except DeliverandoAPIError as exc:
        logger.warning("Bearer validation is unavailable (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication validation is not available.",
        ) from exc
    return credentials.credentials


@router.post(
    "/api/chat", response_model=ChatResponse, response_model_exclude_none=True
)
async def chat(
    body: ChatRequest,
    request: Request,
    access_token: str = Depends(require_authenticated_user),
) -> ChatResponse:
    agent = request.app.state.agent
    try:
        answer = await agent.invoke(
            body.message,
            body.conversation_id,
            access_token,
            choice=body.choice,
        )
    except AgentExecutionError as exc:
        raise _agent_failed(exc) from exc
    return _chat_response(agent, body.conversation_id, answer, access_token)


@router.post(
    "/api/chat/upload", response_model=ChatResponse, response_model_exclude_none=True
)
async def chat_upload(
    request: Request,
    file: Annotated[UploadFile, File()],
    conversation_id: Annotated[str, Form(min_length=1, max_length=128)],
    access_token: Annotated[str, Depends(require_authenticated_user)],
    message: Annotated[str, Form(max_length=1000)] = "",
) -> ChatResponse:
    """Chat message with a spreadsheet of shipments to create (.xlsx or .csv)."""
    conversation_id, sheet = await _read_upload(request, file, conversation_id)
    agent = request.app.state.agent
    try:
        answer = await agent.invoke_with_upload(
            sheet, message, conversation_id, access_token
        )
    except AgentExecutionError as exc:
        raise _agent_failed(exc) from exc
    return _chat_response(agent, conversation_id, answer, access_token)


@router.post("/api/chat/stream")
async def chat_stream(
    body: ChatRequest,
    request: Request,
    access_token: str = Depends(require_authenticated_user),
) -> StreamingResponse:
    """Like `/api/chat`, but reports each step live; see `_stream_reply`."""
    agent: ShipmentAgent = request.app.state.agent
    return _stream_reply(
        agent,
        agent.stream(
            body.message, body.conversation_id, access_token, choice=body.choice
        ),
        body.conversation_id,
        access_token,
    )


@router.post("/api/chat/upload/stream")
async def chat_upload_stream(
    request: Request,
    file: Annotated[UploadFile, File()],
    conversation_id: Annotated[str, Form(min_length=1, max_length=128)],
    access_token: Annotated[str, Depends(require_authenticated_user)],
    message: Annotated[str, Form(max_length=1000)] = "",
) -> StreamingResponse:
    """Like `/api/chat/upload`, but reports each step live.

    A file that cannot be used is still refused with a plain 4xx before
    anything is streamed.
    """
    conversation_id, sheet = await _read_upload(request, file, conversation_id)
    agent: ShipmentAgent = request.app.state.agent
    return _stream_reply(
        agent,
        agent.stream(message, conversation_id, access_token, sheet=sheet),
        conversation_id,
        access_token,
    )


@router.delete(
    "/api/chat/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_conversation(
    conversation_id: Annotated[str, Path(min_length=1, max_length=128)],
    request: Request,
    access_token: Annotated[str, Depends(require_authenticated_user)],
) -> Response:
    """Forget a conversation the user deleted from their chat history.

    Idempotent: a conversation the server no longer holds (expired, restarted,
    or deleted before) is also answered with 204.
    """
    agent: ShipmentAgent = request.app.state.agent
    await agent.forget_conversation(conversation_id.strip(), access_token)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


FormOptionField = Literal[
    "shipment_type", "shipper", "destination_shipper",
    "state", "zone", "origin_state", "origin_zone",
]


@router.get("/api/chat/field-options")
async def field_options(
    request: Request,
    field: Annotated[FormOptionField, Query()],
    access_token: Annotated[str, Depends(require_authenticated_user)],
    state: Annotated[str | None, Query(max_length=100)] = None,
    shipment_type: Annotated[str | None, Query(max_length=40)] = None,
) -> dict[str, Any]:
    """The values the new shipment form can offer for a field, read for this user.

    The same lists the assistant offers as buttons: the shipment types enabled
    for the account, its shippers for a type, the regions, and a region's zones.
    """
    if not request.app.state.deliverando_api.settings.shipment_create_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Creating shipments is not enabled for the assistant.",
        )
    options = request.app.state.shipment_options
    try:
        values = await options.option_values(
            FieldOptionsInput(field=field, state=state, shipment_type=shipment_type),
            access_token,
        )
    except DeliverandoUnauthorizedError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="The supplied access token is invalid or expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except DeliverandoForbiddenError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="The supplied access token does not have permission.",
        ) from exc
    except DeliverandoAPIError as exc:
        logger.warning("Field options are unavailable (%s).", type(exc).__name__)
        values = {"error": "The options cannot be read right now."}
    if isinstance(values, dict):
        # A region that does not resolve, or a type the account cannot use:
        # the form falls back to free text, which the assistant checks later.
        return {"field": field, "options": [], "error": values.get("error")}
    return {"field": field, "options": values}


@router.get("/api/chat/shipment-template")
async def shipment_template() -> Response:
    """Blank spreadsheet with the columns the upload understands; holds no data."""
    return Response(
        content=build_template(),
        media_type=XLSX_MEDIA_TYPE,
        headers={"Content-Disposition": 'attachment; filename="shipments-template.xlsx"'},
    )


async def _read_upload(
    request: Request, file: UploadFile, conversation_id: str
) -> tuple[str, ShipmentSheet]:
    conversation_id = conversation_id.strip()
    if not conversation_id:
        raise _upload_refused("invalid_request", "conversation_id must not be blank.")
    if not request.app.state.deliverando_api.settings.shipment_create_enabled:
        raise _upload_refused(
            "creation_disabled", "Creating shipments is not enabled for the assistant."
        )
    content = await file.read(MAX_FILE_BYTES + 1)
    try:
        return conversation_id, read_shipment_sheet(file.filename or "", content)
    except SheetError as exc:
        raise _upload_refused(
            exc.code, str(exc),
            status.HTTP_413_CONTENT_TOO_LARGE if exc.code == "too_large" else None,
        ) from exc


def _stream_reply(
    agent: ShipmentAgent,
    events: AsyncIterator[Progress | Reply],
    conversation_id: str,
    access_token: str,
) -> StreamingResponse:
    """Newline-delimited JSON: `status` events, then one `answer` or `error`.

    The run is detached from the connection, so closing the chat never stops
    a confirmed action half way.
    """

    async def lines() -> AsyncIterator[str]:
        try:
            async for event in run_detached(events):
                if isinstance(event, Progress):
                    yield _ndjson(event.as_event())
                else:
                    response = _chat_response(
                        agent, conversation_id, event.answer, access_token
                    )
                    yield _ndjson({"type": "answer", **response.model_dump(exclude_none=True)})
        except AgentExecutionError as exc:
            logger.error("Chat request failed (%s).", type(exc).__name__)
            yield _ndjson(
                {"type": "error", "message": "The assistant could not complete the request."}
            )

    return StreamingResponse(
        lines(),
        media_type="application/x-ndjson",
        # Proxies must pass each line on at once, not buffer the reply.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _ndjson(event: dict[str, Any]) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"


def _chat_response(
    agent: ShipmentAgent, conversation_id: str, answer: str, access_token: str
) -> ChatResponse:
    suggestions = agent.suggestions_for(conversation_id, access_token)
    display = agent.display_for(conversation_id, access_token)
    return ChatResponse(
        conversation_id=conversation_id,
        answer=answer,
        requires_confirmation=agent.awaits_confirmation(
            conversation_id, access_token
        ),
        suggestions=(
            SuggestionsModel(
                field=suggestions.field,
                options=[
                    SuggestedOptionModel(value=o.value, label=o.label)
                    for o in suggestions.options
                ],
            )
            if suggestions is not None
            else None
        ),
        display=[DisplayBlockModel(**block) for block in display] or None,
    )


def _agent_failed(exc: Exception) -> HTTPException:
    logger.error("Chat request failed (%s).", type(exc).__name__)
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail="The assistant could not complete the request.",
    )


def _upload_refused(
    code: str, message: str, status_code: int | None = None
) -> HTTPException:
    # `code` lets the web app show its own translated message.
    return HTTPException(
        status_code=status_code or status.HTTP_400_BAD_REQUEST,
        detail={"code": code, "message": message},
    )
