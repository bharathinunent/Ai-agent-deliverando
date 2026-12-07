"""Login endpoint that proxies credentials to Deliverando and returns its token response."""

import logging

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import JSONResponse

from app.models.chat_models import LoginRequest
from app.services.deliverando_api import (
    DeliverandoAPIError,
    EndpointNotConfiguredError,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/api/auth/login", tags=["auth"])
async def login(body: LoginRequest, request: Request) -> JSONResponse:
    """Log in with Deliverando credentials.

    Returns Deliverando's response unchanged. Use the access token it contains as
    `Authorization: Bearer <token>` when calling `/api/chat`.
    """
    try:
        result = await request.app.state.deliverando_api.login(body.model_dump())
    except EndpointNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The login endpoint is not configured (DELIVERANDO_LOGIN_PATH).",
        ) from exc
    except DeliverandoAPIError as exc:
        logger.warning("Login request failed (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The Deliverando login service could not be reached.",
        ) from exc
    return JSONResponse(status_code=result.status_code, content=result.data)
