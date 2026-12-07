"""Chat endpoint and fail-closed bearer authentication dependency."""

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.agent.graph import AgentExecutionError
from app.models.chat_models import ChatRequest, ChatResponse
from app.services.deliverando_api import (
    DeliverandoAPIError,
    DeliverandoForbiddenError,
    DeliverandoUnauthorizedError,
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


@router.post("/api/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    request: Request,
    access_token: str = Depends(require_authenticated_user),
) -> ChatResponse:
    try:
        answer = await request.app.state.agent.invoke(
            body.message,
            body.conversation_id,
            access_token,
        )
    except AgentExecutionError as exc:
        logger.error("Chat request failed (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The assistant could not complete the request.",
        ) from exc
    return ChatResponse(conversation_id=body.conversation_id, answer=answer)
