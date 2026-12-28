"""Read-write access to the chatbot's own tables, and nothing else.

Chat history lives in `chatbot_conversations` and `chatbot_messages`, which are
created here when missing. Only these two tables are ever written; the rest of
the database belongs to Deliverando. They have no foreign key to `users`, so
they put no constraint on Deliverando's tables either.
"""

import asyncio
from collections.abc import Callable
import time
from typing import Any, TypeVar

import pymysql
from pymysql.constants import CLIENT

from app.config import Settings
from app.services.shipment_database import STATEMENT_TIMEOUT_SECONDS, ShipmentDatabase

T = TypeVar("T")

# After a failed connection, how long to answer "unavailable" straight away
# rather than make every chat message wait for the connection to time out.
RECONNECT_AFTER_SECONDS = 30

TABLES = (
    """
    CREATE TABLE IF NOT EXISTS chatbot_conversations (
        id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
        user_id INT NOT NULL COMMENT 'users.USER_ID',
        conversation_id VARCHAR(128) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL,
        title VARCHAR(255) NOT NULL,
        created_at DATETIME(3) NOT NULL COMMENT 'UTC',
        updated_at DATETIME(3) NOT NULL COMMENT 'UTC',
        UNIQUE KEY chatbot_conversations_user_conversation (user_id, conversation_id),
        KEY chatbot_conversations_user_updated (user_id, updated_at)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS chatbot_messages (
        id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
        chatbot_conversation_id BIGINT UNSIGNED NOT NULL,
        message_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
        role VARCHAR(16) NOT NULL COMMENT 'user or assistant',
        text MEDIUMTEXT NOT NULL,
        attachment VARCHAR(255) NULL COMMENT 'name of an uploaded file',
        requires_confirmation TINYINT(1) NOT NULL DEFAULT 0,
        suggestions MEDIUMTEXT NULL COMMENT 'JSON',
        display MEDIUMTEXT NULL COMMENT 'JSON',
        feedback VARCHAR(8) NULL COMMENT 'up or down',
        created_at DATETIME(3) NOT NULL COMMENT 'UTC',
        UNIQUE KEY chatbot_messages_message (message_id),
        KEY chatbot_messages_conversation (chatbot_conversation_id, id),
        CONSTRAINT chatbot_messages_conversation_fk
            FOREIGN KEY (chatbot_conversation_id)
            REFERENCES chatbot_conversations (id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
)


class ChatbotDatabase(ShipmentDatabase):
    unavailable_message = "The chat history is not available right now."

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._tables_ready = False
        self._tables_lock = asyncio.Lock()
        self._down_until = 0.0

    async def transaction(self, work: Callable[[Any], T]) -> T:
        """Run `work(cursor)` in one transaction, creating the tables first if needed."""
        await self.create_tables()

        def in_transaction(cursor: Any) -> T:
            # If `work` fails the connection is closed, which rolls it back.
            cursor.execute("START TRANSACTION")
            result = work(cursor)
            cursor.execute("COMMIT")
            return result

        return await self.run(in_transaction)

    async def create_tables(self) -> None:
        async with self._tables_lock:
            if self._tables_ready:
                return

            def create(cursor: Any) -> None:
                for statement in TABLES:
                    cursor.execute(statement)

            await self.run(create)
            self._tables_ready = True

    def _connect(self) -> Any:
        if time.monotonic() < self._down_until:
            raise pymysql.OperationalError(2003, "The database was just unreachable.")
        try:
            return super()._connect()
        except (pymysql.MySQLError, OSError):
            self._down_until = time.monotonic() + RECONNECT_AFTER_SECONDS
            raise

    def _connect_options(self) -> dict[str, Any]:
        return {
            "init_command": f"SET SESSION max_statement_time = {STATEMENT_TIMEOUT_SECONDS}",
            # An UPDATE reports the rows it found, also when nothing changed.
            "client_flag": CLIENT.FOUND_ROWS,
        }
