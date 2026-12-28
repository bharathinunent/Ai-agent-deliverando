"""FastAPI application factory and managed service lifecycle."""

import asyncio
from contextlib import asynccontextmanager
import logging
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
from app.services.chatbot_database import ChatbotDatabase
from app.services.chatbot_history import ChatbotHistory
from app.services.chatbot_users import ChatbotUsers
from app.services.deliverando_api import DeliverandoAPIService
from app.services.shipment_database import DatabaseError
from app.tools.shipment_actions import ShipmentActionTools

logger = logging.getLogger(__name__)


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
            history_database = (
                ChatbotDatabase(loaded_settings) if loaded_settings.history_enabled else None
            )
            users = (
                ChatbotUsers(api_service, history_database)
                if history_database is not None
                else None
            )
            application.state.chatbot_users = users
            application.state.chatbot_history = (
                ChatbotHistory(history_database) if history_database is not None else None
            )
            agent = ShipmentAgent(loaded_settings, api_service, users=users)
            application.state.agent = agent
            application.state.shipment_options = ShipmentActionTools(api_service)
            warming = asyncio.create_task(_warm_up(agent, history_database))
            try:
                yield
            finally:
                await warming
                await agent.close()
                if history_database is not None:
                    await history_database.close()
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
        allow_methods=["GET", "POST", "PUT", "DELETE"],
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


async def _warm_up(agent: ShipmentAgent, history: ChatbotDatabase | None) -> None:
    if history is None:
        await agent.warm_up()
        return
    # Tables that cannot be created now are tried again when history is used.
    await asyncio.gather(
        agent.warm_up(), _create_history_tables(history), return_exceptions=True
    )


async def _create_history_tables(history: ChatbotDatabase) -> None:
    try:
        await history.create_tables()
    except DatabaseError:
        logger.warning("The chat history tables are not available yet.")


app = create_app()
