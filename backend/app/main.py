"""FastAPI application factory and managed service lifecycle."""

from contextlib import asynccontextmanager
import os
from typing import AsyncGenerator

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agent.graph import ShipmentAgent
from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.config import Settings
from app.services.deliverando_api import DeliverandoAPIService
from app.tools.shipment_actions import ShipmentActionTools


def create_app(
    settings: Settings | None = None,
    deliverando_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    if settings is None:
        load_dotenv()
        angular_origin = os.environ.get("ANGULAR_ORIGIN", "http://localhost:4200")
    else:
        angular_origin = settings.angular_origin

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
        loaded_settings = settings or Settings.from_environment()
        api_service = DeliverandoAPIService(loaded_settings, deliverando_transport)
        await api_service.open()
        try:
            application.state.settings = loaded_settings
            application.state.deliverando_api = api_service
            application.state.agent = ShipmentAgent(loaded_settings, api_service)
            application.state.shipment_options = ShipmentActionTools(api_service)
            yield
        finally:
            await api_service.close()

    application = FastAPI(
        title="Deliverando AI Agent",
        description="Read-only shipment assistant.",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[angular_origin],
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )
    application.include_router(auth_router)
    application.include_router(chat_router)

    @application.get("/", tags=["health"])
    async def root() -> dict[str, str]:
        return {"service": "Deliverando AI Agent", "status": "ok"}

    @application.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return application


app = create_app()
