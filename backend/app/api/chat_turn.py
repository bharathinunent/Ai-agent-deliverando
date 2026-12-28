"""Saves a chat message and its reply in the user's history.

Used by all chat endpoints. The history is an extra: when the user cannot be
identified or the database is down, the chat still answers, without saving.
"""

import asyncio
from datetime import datetime, timezone
import logging
import uuid

from fastapi import FastAPI

from app.agent.graph import ShipmentAgent
from app.models.chat_models import ChatResponse
from app.services.chatbot_history import MAX_RECALLED_MESSAGES, ChatbotHistory
from app.services.deliverando_api import DeliverandoAPIError
from app.services.shipment_database import DatabaseError

logger = logging.getLogger(__name__)

# The longest a reply is held up by the history.
START_TIMEOUT_SECONDS = 6


class ChatTurn:
    def __init__(
        self,
        app: FastAPI,
        conversation_id: str,
        access_token: str,
        text: str,
        attachment: str | None = None,
    ) -> None:
        self._agent: ShipmentAgent = app.state.agent
        self._users = app.state.chatbot_users
        self._history: ChatbotHistory | None = app.state.chatbot_history
        self._conversation_id = conversation_id
        self._access_token = access_token
        self._text = text
        self._attachment = attachment
        self._user_id: int | None = None
        self._answered_at = datetime.now(timezone.utc)
        self._saving_question: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Save the message, and remind the assistant of a reopened conversation."""
        if self._history is None:
            return
        try:
            async with asyncio.timeout(START_TIMEOUT_SECONDS):
                self._user_id = await self._users.resolve(self._access_token)
                # Saved while the assistant works, so it does not delay the reply.
                self._saving_question = asyncio.create_task(
                    self._save_question(self._history, self._user_id)
                )
                if not await self._agent.remembers(
                    self._conversation_id, self._access_token
                ):
                    earlier = await self._history.messages(
                        self._user_id, self._conversation_id, MAX_RECALLED_MESSAGES
                    )
                    await self._agent.recall(
                        self._conversation_id, self._access_token, earlier
                    )
        except (DeliverandoAPIError, DatabaseError, TimeoutError) as exc:
            logger.warning("Chat history is unavailable (%s).", type(exc).__name__)

    def identify(self, response: ChatResponse) -> ChatResponse:
        """Give a reply that will be saved its id, which feedback refers to."""
        if self._user_id is None:
            return response
        self._answered_at = datetime.now(timezone.utc)
        return response.model_copy(update={"message_id": uuid.uuid4().hex})

    async def finish(self, response: ChatResponse | None = None) -> None:
        """Save the reply, if there is one, after the message it answers."""
        if self._saving_question is not None:
            await self._saving_question
        if (
            self._history is None
            or self._user_id is None
            or response is None
            or response.message_id is None
        ):
            return
        content = response.model_dump(exclude_none=True)
        try:
            await self._history.add_answer(
                self._user_id,
                self._conversation_id,
                response.message_id,
                response.answer,
                self._answered_at,
                requires_confirmation=response.requires_confirmation,
                suggestions=content.get("suggestions"),
                display=content.get("display"),
            )
        except DatabaseError:
            logger.warning("A chat reply could not be saved.")

    async def _save_question(self, history: ChatbotHistory, user_id: int) -> None:
        try:
            await history.add_question(
                user_id,
                self._conversation_id,
                uuid.uuid4().hex,
                self._text,
                self._attachment,
            )
        except DatabaseError:
            logger.warning("A chat message could not be saved.")
