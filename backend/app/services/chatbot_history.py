"""Saved chat conversations, per user, in the `chatbot_*` tables.

Every query is limited to the user it is made for, so a conversation id alone
never gives access to someone else's conversation.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Any, Literal

from app.services.chatbot_database import ChatbotDatabase

MAX_LISTED_CONVERSATIONS = 200
# The newest messages of a very long conversation.
MAX_LOADED_MESSAGES = 200
# How much of a reopened conversation the assistant is reminded of.
MAX_RECALLED_MESSAGES = 20
TITLE_MAX_LENGTH = 80
ATTACHMENT_MAX_LENGTH = 255

Role = Literal["user", "assistant"]
Feedback = Literal["up", "down"]

_CONVERSATION_ROW = """
SELECT id FROM chatbot_conversations
WHERE user_id = %(user_id)s AND conversation_id = %(conversation_id)s
"""
_NEWEST_MESSAGES = """
SELECT m.message_id, m.role, m.text, m.attachment, m.requires_confirmation,
       m.suggestions, m.display, m.feedback, m.created_at
FROM chatbot_messages m
JOIN chatbot_conversations c ON c.id = m.chatbot_conversation_id
WHERE c.user_id = %(user_id)s AND c.conversation_id = %(conversation_id)s
ORDER BY m.created_at DESC, m.id DESC LIMIT %(limit)s
"""
_INSERT_MESSAGE = """
INSERT INTO chatbot_messages
    (chatbot_conversation_id, message_id, role, text, attachment,
     requires_confirmation, suggestions, display, created_at)
VALUES
    (%(row_id)s, %(message_id)s, %(role)s, %(text)s, %(attachment)s,
     %(requires_confirmation)s, %(suggestions)s, %(display)s, %(now)s)
"""


@dataclass(frozen=True)
class SavedConversation:
    id: str
    title: str
    updated_at: datetime
    message_count: int


@dataclass(frozen=True)
class SavedMessage:
    id: str
    role: Role
    text: str
    sent_at: datetime
    attachment: str | None = None
    requires_confirmation: bool = False
    suggestions: dict[str, Any] | None = None
    display: list[dict[str, Any]] | None = None
    feedback: Feedback | None = None


class ChatbotHistory:
    def __init__(self, database: ChatbotDatabase) -> None:
        self._database = database

    async def conversations(self, user_id: int) -> list[SavedConversation]:
        """The user's conversations, most recently used first."""

        def read(cursor: Any) -> list[dict[str, Any]]:
            cursor.execute(
                "SELECT c.conversation_id, c.title, c.updated_at, "
                "(SELECT COUNT(*) FROM chatbot_messages m "
                "WHERE m.chatbot_conversation_id = c.id) AS message_count "
                "FROM chatbot_conversations c WHERE c.user_id = %(user_id)s "
                "ORDER BY c.updated_at DESC, c.id DESC LIMIT %(limit)s",
                {"user_id": user_id, "limit": MAX_LISTED_CONVERSATIONS},
            )
            return list(cursor.fetchall())

        await self._database.create_tables()
        return [
            SavedConversation(
                id=row["conversation_id"],
                title=row["title"],
                updated_at=_utc(row["updated_at"]),
                message_count=row["message_count"],
            )
            for row in await self._database.run(read)
        ]

    async def messages(
        self, user_id: int, conversation_id: str, limit: int = MAX_LOADED_MESSAGES
    ) -> list[SavedMessage]:
        """The conversation's newest messages, oldest first; empty if there is none."""
        await self._database.create_tables()
        rows = await self._database.select(
            _NEWEST_MESSAGES,
            {"user_id": user_id, "conversation_id": conversation_id, "limit": limit},
        )
        return [_message(row) for row in reversed(rows)]

    async def add_question(
        self,
        user_id: int,
        conversation_id: str,
        message_id: str,
        text: str,
        attachment: str | None = None,
    ) -> None:
        """Save what the user sent, starting the conversation if it is new.

        A question sent again because it got no answer is kept once.
        """
        attachment = attachment[:ATTACHMENT_MAX_LENGTH] if attachment else None
        now = _column_time(datetime.now(timezone.utc))
        key = {"user_id": user_id, "conversation_id": conversation_id}

        def save(cursor: Any) -> None:
            cursor.execute(
                "INSERT INTO chatbot_conversations "
                "(user_id, conversation_id, title, created_at, updated_at) "
                "VALUES (%(user_id)s, %(conversation_id)s, %(title)s, %(now)s, %(now)s) "
                "ON DUPLICATE KEY UPDATE updated_at = VALUES(updated_at)",
                {**key, "title": title_of(text or attachment or ""), "now": now},
            )
            cursor.execute(_CONVERSATION_ROW, key)
            row_id = cursor.fetchone()["id"]
            cursor.execute(
                "SELECT role, text, attachment FROM chatbot_messages "
                "WHERE chatbot_conversation_id = %(row_id)s "
                "ORDER BY created_at DESC, id DESC LIMIT 1",
                {"row_id": row_id},
            )
            last = cursor.fetchone()
            if last == {"role": "user", "text": text, "attachment": attachment}:
                return
            cursor.execute(
                _INSERT_MESSAGE,
                {
                    "row_id": row_id,
                    "message_id": message_id,
                    "role": "user",
                    "text": text,
                    "attachment": attachment,
                    "requires_confirmation": False,
                    "suggestions": None,
                    "display": None,
                    "now": now,
                },
            )

        await self._database.transaction(save)

    async def add_answer(
        self,
        user_id: int,
        conversation_id: str,
        message_id: str,
        text: str,
        sent_at: datetime,
        *,
        requires_confirmation: bool = False,
        suggestions: dict[str, Any] | None = None,
        display: list[dict[str, Any]] | None = None,
    ) -> None:
        """Save the reply, unless the user deleted the conversation meanwhile.

        `sent_at` keeps the order right when the user's next message is saved
        before this reply is.
        """
        now = _column_time(sent_at)

        def save(cursor: Any) -> None:
            cursor.execute(
                _CONVERSATION_ROW + " FOR UPDATE",
                {"user_id": user_id, "conversation_id": conversation_id},
            )
            conversation = cursor.fetchone()
            if conversation is None:
                return
            cursor.execute(
                _INSERT_MESSAGE,
                {
                    "row_id": conversation["id"],
                    "message_id": message_id,
                    "role": "assistant",
                    "text": text,
                    "attachment": None,
                    "requires_confirmation": requires_confirmation,
                    "suggestions": _to_json(suggestions),
                    "display": _to_json(display),
                    "now": now,
                },
            )
            cursor.execute(
                "UPDATE chatbot_conversations "
                "SET updated_at = GREATEST(updated_at, %(now)s) "
                "WHERE id = %(row_id)s",
                {"now": now, "row_id": conversation["id"]},
            )

        await self._database.transaction(save)

    async def set_feedback(
        self,
        user_id: int,
        conversation_id: str,
        message_id: str,
        feedback: Feedback | None,
    ) -> bool:
        """Save the user's thumbs up or down; False when there is no such answer."""

        def save(cursor: Any) -> bool:
            return cursor.execute(
                "UPDATE chatbot_messages m "
                "JOIN chatbot_conversations c ON c.id = m.chatbot_conversation_id "
                "SET m.feedback = %(feedback)s "
                "WHERE c.user_id = %(user_id)s "
                "AND c.conversation_id = %(conversation_id)s "
                "AND m.message_id = %(message_id)s AND m.role = 'assistant'",
                {
                    "feedback": feedback,
                    "user_id": user_id,
                    "conversation_id": conversation_id,
                    "message_id": message_id,
                },
            ) > 0

        return await self._database.transaction(save)

    async def delete(self, user_id: int, conversation_id: str) -> None:
        # The messages go with it (ON DELETE CASCADE).
        await self._database.transaction(
            lambda cursor: cursor.execute(
                "DELETE FROM chatbot_conversations WHERE user_id = %(user_id)s "
                "AND conversation_id = %(conversation_id)s",
                {"user_id": user_id, "conversation_id": conversation_id},
            )
        )

    async def delete_all(self, user_id: int) -> list[str]:
        """Delete all the user's conversations; returns their ids."""

        def remove(cursor: Any) -> list[str]:
            cursor.execute(
                "SELECT conversation_id FROM chatbot_conversations "
                "WHERE user_id = %(user_id)s FOR UPDATE",
                {"user_id": user_id},
            )
            ids = [row["conversation_id"] for row in cursor.fetchall()]
            cursor.execute(
                "DELETE FROM chatbot_conversations WHERE user_id = %(user_id)s",
                {"user_id": user_id},
            )
            return ids

        return await self._database.transaction(remove)


def title_of(text: str) -> str:
    title = " ".join(text.split())
    if len(title) > TITLE_MAX_LENGTH:
        return title[: TITLE_MAX_LENGTH - 1] + "…"
    return title


def _message(row: dict[str, Any]) -> SavedMessage:
    return SavedMessage(
        id=row["message_id"],
        role=row["role"],
        text=row["text"],
        sent_at=_utc(row["created_at"]),
        attachment=row["attachment"],
        requires_confirmation=bool(row["requires_confirmation"]),
        suggestions=json.loads(row["suggestions"]) if row["suggestions"] else None,
        display=json.loads(row["display"]) if row["display"] else None,
        feedback=row["feedback"],
    )


def _to_json(value: Any) -> str | None:
    return json.dumps(value, ensure_ascii=False) if value else None


def _column_time(value: datetime) -> datetime:
    """The columns hold UTC without a time zone, to the millisecond."""
    value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value.replace(microsecond=value.microsecond // 1000 * 1000)


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc)
