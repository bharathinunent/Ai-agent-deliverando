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
from app.api.chat_turn import ChatTurn
from app.models.chat_models import (
    ChatRequest,
    ChatResponse,
    ConversationListModel,
    ConversationModel,
    ConversationSummaryModel,
    DisplayBlockModel,
    FeedbackRequest,
    SavedMessageModel,
    SuggestedOptionModel,
    SuggestionsModel,
)
from app.services.chatbot_history import ChatbotHistory
from app.services.deliverando_api import (
    DeliverandoAPIError,
    DeliverandoForbiddenError,
    DeliverandoUnauthorizedError,
)
from app.services.shipment_database import DatabaseError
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
    turn = ChatTurn(request.app, body.conversation_id, access_token, body.message)
    await turn.start()
    try:
        answer = await agent.invoke(
            body.message,
            body.conversation_id,
            access_token,
            choice=body.choice,
        )
    except AgentExecutionError as exc:
        await turn.finish()
        raise _agent_failed(exc) from exc
    response = turn.identify(
        _chat_response(agent, body.conversation_id, answer, access_token)
    )
    await turn.finish(response)
    return response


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
    turn = ChatTurn(
        request.app, conversation_id, access_token, message.strip(), sheet.file_name
    )
    await turn.start()
    try:
        answer = await agent.invoke_with_upload(
            sheet, message, conversation_id, access_token
        )
    except AgentExecutionError as exc:
        await turn.finish()
        raise _agent_failed(exc) from exc
    response = turn.identify(
        _chat_response(agent, conversation_id, answer, access_token)
    )
    await turn.finish(response)
    return response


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
        ChatTurn(request.app, body.conversation_id, access_token, body.message),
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
        ChatTurn(
            request.app, conversation_id, access_token, message.strip(), sheet.file_name
        ),
    )


async def require_history_user(
    request: Request,
    access_token: Annotated[str, Depends(require_authenticated_user)],
) -> int:
    """The user whose saved conversations the request is about."""
    if request.app.state.chatbot_users is None:
        raise _history_unavailable()
    try:
        return await request.app.state.chatbot_users.resolve(access_token)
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
    except (DeliverandoAPIError, DatabaseError) as exc:
        logger.warning("The chat user cannot be checked (%s).", type(exc).__name__)
        raise _history_unavailable() from exc


ConversationId = Annotated[str, Path(min_length=1, max_length=128)]
HistoryUser = Annotated[int, Depends(require_history_user)]


@router.get("/api/chat/conversations")
async def list_conversations(
    request: Request, user_id: HistoryUser
) -> ConversationListModel:
    """The user's saved conversations, most recently used first."""
    history: ChatbotHistory = request.app.state.chatbot_history
    try:
        conversations = await history.conversations(user_id)
    except DatabaseError as exc:
        raise _history_unavailable() from exc
    return ConversationListModel(
        conversations=[
            ConversationSummaryModel(
                id=c.id,
                title=c.title,
                updated_at=c.updated_at,
                message_count=c.message_count,
            )
            for c in conversations
        ]
    )


@router.get(
    "/api/chat/conversations/{conversation_id}", response_model_exclude_none=True
)
async def get_conversation(
    conversation_id: ConversationId,
    request: Request,
    user_id: HistoryUser,
    access_token: Annotated[str, Depends(require_authenticated_user)],
) -> ConversationModel:
    """The messages of one of the user's saved conversations, oldest first."""
    conversation_id = conversation_id.strip()
    history: ChatbotHistory = request.app.state.chatbot_history
    try:
        saved = await history.messages(user_id, conversation_id)
    except DatabaseError as exc:
        raise _history_unavailable() from exc
    if not saved:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="No such conversation."
        )
    messages = [
        SavedMessageModel(
            id=m.id,
            role=m.role,
            text=m.text,
            sent_at=m.sent_at,
            attachment=m.attachment,
            display=m.display,
            feedback=m.feedback,
        )
        for m in saved
    ]
    # Only the latest reply can still be acted on, and Confirm only while the
    # action it prepared is waiting.
    agent: ShipmentAgent = request.app.state.agent
    messages[-1].requires_confirmation = saved[
        -1
    ].requires_confirmation and agent.awaits_confirmation(conversation_id, access_token)
    if saved[-1].suggestions is not None:
        messages[-1].suggestions = SuggestionsModel(**saved[-1].suggestions)
    return ConversationModel(id=conversation_id, messages=messages)


@router.put(
    "/api/chat/conversations/{conversation_id}/messages/{message_id}/feedback",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def set_message_feedback(
    conversation_id: ConversationId,
    message_id: Annotated[str, Path(min_length=1, max_length=32)],
    body: FeedbackRequest,
    request: Request,
    user_id: HistoryUser,
) -> Response:
    """Save the user's thumbs up or down on a reply; null takes it back."""
    history: ChatbotHistory = request.app.state.chatbot_history
    try:
        found = await history.set_feedback(
            user_id, conversation_id.strip(), message_id, body.feedback
        )
    except DatabaseError as exc:
        raise _history_unavailable() from exc
    if not found:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="No such message."
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete(
    "/api/chat/conversations", status_code=status.HTTP_204_NO_CONTENT
)
async def delete_all_conversations(
    request: Request,
    user_id: HistoryUser,
    access_token: Annotated[str, Depends(require_authenticated_user)],
) -> Response:
    """Delete all the user's saved conversations."""
    history: ChatbotHistory = request.app.state.chatbot_history
    try:
        deleted = await history.delete_all(user_id)
    except DatabaseError as exc:
        raise _history_unavailable() from exc
    for conversation_id in deleted:
        await request.app.state.agent.forget_conversation(conversation_id, access_token)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete(
    "/api/chat/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_conversation(
    conversation_id: ConversationId,
    request: Request,
    access_token: Annotated[str, Depends(require_authenticated_user)],
) -> Response:
    """Delete one of the user's conversations, saved and in memory.

    Idempotent: a conversation that does not exist (any more) is also answered
    with 204. If it cannot be deleted from the history, that is a 503.
    """
    conversation_id = conversation_id.strip()
    history: ChatbotHistory | None = request.app.state.chatbot_history
    if history is not None:
        user_id = await require_history_user(request, access_token)
        try:
            await history.delete(user_id, conversation_id)
        except DatabaseError as exc:
            raise _history_unavailable() from exc
    agent: ShipmentAgent = request.app.state.agent
    await agent.forget_conversation(conversation_id, access_token)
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
    turn: ChatTurn,
) -> StreamingResponse:
    """Newline-delimited JSON: `status` events, then one `answer` or `error`.

    The run is detached from the connection, so closing the chat never stops
    a confirmed action half way, and its reply is still saved.
    """

    async def saved_events() -> AsyncIterator[Progress | ChatResponse]:
        response: ChatResponse | None = None
        await turn.start()
        try:
            async for event in events:
                if isinstance(event, Progress):
                    yield event
                else:
                    response = turn.identify(
                        _chat_response(agent, conversation_id, event.answer, access_token)
                    )
                    # Sent before it is saved, so saving does not hold it up.
                    yield response
        finally:
            await turn.finish(response)

    async def lines() -> AsyncIterator[str]:
        try:
            async for event in run_detached(saved_events()):
                if isinstance(event, Progress):
                    yield _ndjson(event.as_event())
                else:
                    yield _ndjson({"type": "answer", **event.model_dump(exclude_none=True)})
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


def _history_unavailable() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="The chat history is not available right now.",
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
