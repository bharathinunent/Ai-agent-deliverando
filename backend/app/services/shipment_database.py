"""Read-only access to the Deliverando MariaDB database, for shipment reports.

Only the fixed SELECTs in `app/tools/report_tools.py` run here; the model never
supplies SQL. Every session is read-only and has a time limit per statement, so
a report can neither change data nor hold the shared database up.
"""

import asyncio
from collections import deque
from collections.abc import Callable
import logging
import threading
import time
from typing import Any, TypeVar

import pymysql
from pymysql.cursors import DictCursor

from app.config import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T")

CONNECT_TIMEOUT_SECONDS = 10
STATEMENT_TIMEOUT_SECONDS = 15
MAX_CONCURRENT_QUERIES = 4
# Connecting takes seconds, so connections are kept for the next question.
MAX_IDLE_SECONDS = 240


# Client and server codes for a connection that is gone (0: already closed).
_CONNECTION_LOST = {0, 2006, 2013, 2055, 4031}


class DatabaseError(RuntimeError):
    """A query failed. The message is safe to show; details are not included."""


class ShipmentDatabase:
    unavailable_message = "The shipment reports are not available right now."

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._slots = asyncio.Semaphore(MAX_CONCURRENT_QUERIES)
        self._idle: deque[tuple[float, Any]] = deque()
        self._lock = threading.Lock()
        self._closed = False

    async def warm_up(self) -> None:
        """Open the two connections a shipment question needs, ahead of time."""
        await asyncio.gather(
            *(self.select("SELECT 1", {}) for _ in range(2)), return_exceptions=True
        )

    async def close(self) -> None:
        with self._lock:
            self._closed = True
            idle = [connection for _, connection in self._idle]
            self._idle.clear()
        for connection in idle:
            await asyncio.to_thread(_close, connection)

    async def select(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        def read(cursor: Any) -> list[dict[str, Any]]:
            cursor.execute(sql, params)
            return list(cursor.fetchall())

        return await self.run(read)

    async def run(self, work: Callable[[Any], T]) -> T:
        """Run `work(cursor)` on a connection, in a worker thread."""
        async with self._slots:
            try:
                return await asyncio.to_thread(self._run_connected, work)
            except (pymysql.MySQLError, OSError) as exc:
                # The driver's message can contain the host, user and query.
                code = exc.args[0] if exc.args else None
                logger.error(
                    "Database query failed (%s, code %s).",
                    type(exc).__name__,
                    code if isinstance(code, int) else "unknown",
                )
                raise DatabaseError(self.unavailable_message) from exc

    def _run_connected(self, work: Callable[[Any], T]) -> T:
        connection = self._take_idle()
        if connection is not None:
            try:
                return self._run(connection, work)
            except (pymysql.OperationalError, pymysql.InterfaceError) as exc:
                if not (exc.args and exc.args[0] in _CONNECTION_LOST):
                    raise
                # The server had dropped the idle connection: use a new one.
        return self._run(self._connect(), work)

    def _run(self, connection: Any, work: Callable[[Any], T]) -> T:
        try:
            with connection.cursor() as cursor:
                result = work(cursor)
        except BaseException:
            _close(connection)
            raise
        with self._lock:
            if not self._closed:
                self._idle.append((time.monotonic(), connection))
                return result
        _close(connection)
        return result

    def _take_idle(self) -> Any | None:
        expired = []
        found = None
        with self._lock:
            while self._idle and found is None:
                since, connection = self._idle.pop()
                if time.monotonic() - since < MAX_IDLE_SECONDS:
                    found = connection
                else:
                    expired.append(connection)
        for connection in expired:
            _close(connection)
        return found

    def _connect(self) -> Any:
        return pymysql.connect(
            host=self._settings.db_host,
            port=self._settings.db_port,
            user=self._settings.db_user,
            password=self._settings.db_password or "",
            database=self._settings.db_name,
            charset="utf8mb4",
            cursorclass=DictCursor,
            connect_timeout=CONNECT_TIMEOUT_SECONDS,
            read_timeout=STATEMENT_TIMEOUT_SECONDS + 5,
            # One transaction per query, so a reused connection sees new data.
            autocommit=True,
            **self._connect_options(),
        )

    def _connect_options(self) -> dict[str, Any]:
        return {
            "init_command": (
                "SET SESSION tx_read_only = 1, "
                f"max_statement_time = {STATEMENT_TIMEOUT_SECONDS}"
            )
        }


def _close(connection: Any) -> None:
    try:
        connection.close()
    except (pymysql.MySQLError, OSError):
        pass  # already gone
