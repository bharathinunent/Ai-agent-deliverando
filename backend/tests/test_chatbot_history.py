"""Chat history kept per user in the chatbot_* tables."""

from datetime import datetime, timezone
import json
import re
from typing import Any

import httpx
import pymysql
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app.agent.graph import AgentExecutionError, ShipmentAgent
from app.main import create_app
from app.services import chatbot_database, chatbot_users
from app.services.chatbot_database import TABLES, ChatbotDatabase
from app.services.chatbot_history import (
    TITLE_MAX_LENGTH,
    ChatbotHistory,
    SavedConversation,
    SavedMessage,
    title_of,
)
from app.services.chatbot_users import ChatbotUsers
from app.services.deliverando_api import (
    DeliverandoAPIService,
    DeliverandoForbiddenError,
    DeliverandoUnauthorizedError,
)
from app.services.shipment_database import DatabaseError
from tests.test_backend import make_settings
from tests.test_shipment_actions import ToolCallingFakeModel

NOW = datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc)
# token -> user: two logins of user 1, and another user.
OWNERS = {"login-1": 1, "login-2": 1, "other": 2}


class FakeUsers:
    def __init__(self) -> None:
        self.error: Exception | None = None
        self.resolved: set[str] = set()

    async def resolve(self, access_token: str) -> int:
        if self.error is not None:
            raise self.error
        if access_token not in OWNERS:
            raise DeliverandoUnauthorizedError("no")
        self.resolved.add(access_token)
        return OWNERS[access_token]

    def known(self, access_token: str) -> int | None:
        return OWNERS[access_token] if access_token in self.resolved else None


class FakeHistory:
    """Keeps in a dict what ChatbotHistory keeps in the database."""

    def __init__(self) -> None:
        self.saved: dict[tuple[int, str], list[SavedMessage]] = {}
        self.error: Exception | None = None

    def _check(self) -> None:
        if self.error is not None:
            raise self.error

    async def conversations(self, user_id: int) -> list[SavedConversation]:
        self._check()
        return [
            SavedConversation(cid, title_of(m[0].text), m[-1].sent_at, len(m))
            for (uid, cid), m in self.saved.items()
            if uid == user_id
        ]

    async def messages(self, user_id: int, conversation_id: str, limit: int = 200) -> Any:
        self._check()
        return self.saved.get((user_id, conversation_id), [])[-limit:]

    async def add_question(
        self, user_id: int, conversation_id: str, message_id: str, text: str,
        attachment: str | None = None,
    ) -> None:
        self._check()
        self.saved.setdefault((user_id, conversation_id), []).append(
            SavedMessage(message_id, "user", text, NOW, attachment)
        )

    async def add_answer(
        self, user_id: int, conversation_id: str, message_id: str, text: str,
        sent_at: datetime, **extra: Any,
    ) -> None:
        self._check()
        self.saved[(user_id, conversation_id)].append(
            SavedMessage(message_id, "assistant", text, sent_at, **extra)
        )

    async def set_feedback(
        self, user_id: int, conversation_id: str, message_id: str, feedback: Any
    ) -> bool:
        self._check()
        return any(m.id == message_id for m in self.saved.get((user_id, conversation_id), []))

    async def delete(self, user_id: int, conversation_id: str) -> None:
        self._check()
        self.saved.pop((user_id, conversation_id), None)

    async def delete_all(self, user_id: int) -> list[str]:
        self._check()
        ids = [cid for uid, cid in self.saved if uid == user_id]
        for cid in ids:
            del self.saved[(user_id, cid)]
        return ids


class RecordingModel(ToolCallingFakeModel):
    seen: list[Any] = []

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        self.seen.append([m.content for m in messages if not m.type == "system"])
        return super()._generate(messages, *args, **kwargs)


def _replies() -> Any:
    while True:
        yield AIMessage(content="Assistant reply.")


class Chat:
    """The app with a fake history and model; `restart` empties its memory."""

    def __init__(self, client: TestClient) -> None:
        self.client = client
        self.state = client.app.state  # type: ignore[attr-defined]
        self.users = self.state.chatbot_users = FakeUsers()
        self.history = self.state.chatbot_history = FakeHistory()
        self.restart()

    def restart(self) -> None:
        self.users.resolved.clear()
        self.model = RecordingModel(messages=_replies(), seen=[])
        self.state.agent = ShipmentAgent(
            self.state.settings, self.state.deliverando_api, model=self.model,
            users=self.users,  # type: ignore[arg-type]
        )

    def call(self, method: str, path: str, token: str = "login-1", **kwargs: Any) -> Any:
        return self.client.request(
            method, f"/api/chat{path}",
            headers={"Authorization": f"Bearer {token}"}, **kwargs,
        )

    def ask(self, message: str, conversation: str = "c1", token: str = "login-1",
            path: str = "") -> Any:
        return self.call(
            "POST", path, token,
            json={"message": message, "conversation_id": conversation},
        )


@pytest.fixture
def chat() -> Any:
    with TestClient(create_app(make_settings(auth_validation_path=None))) as client:
        yield Chat(client)


@pytest.mark.parametrize("path", ["", "/stream"])
def test_messages_are_saved_and_read_back_after_another_login(chat: Chat, path: str) -> None:
    reply = chat.ask("Tell me a story", path=path)
    answer = json.loads(reply.text.splitlines()[-1])
    assert re.fullmatch(r"[0-9a-f]{32}", answer["message_id"])

    listed = chat.call("GET", "/conversations", "login-2").json()["conversations"]
    assert [(c["id"], c["title"], c["message_count"]) for c in listed] == [
        ("c1", "Tell me a story", 2)
    ]
    messages = chat.call("GET", "/conversations/c1", "login-2").json()["messages"]
    assert [(m["role"], m["text"]) for m in messages] == [
        ("user", "Tell me a story"), ("assistant", "Assistant reply."),
    ]
    assert messages[1]["id"] == answer["message_id"]
    assert datetime.fromisoformat(messages[0]["sent_at"]).utcoffset() is not None


def test_a_user_cannot_reach_another_users_conversation(chat: Chat) -> None:
    chat.ask("Tell me a story")

    assert chat.call("GET", "/conversations", "other").json() == {"conversations": []}
    assert chat.call("GET", "/conversations/c1", "other").status_code == 404
    assert chat.call("DELETE", "/conversations/c1", "other").status_code == 204
    assert chat.call("DELETE", "/conversations", "other").status_code == 204
    chat.ask("What did I ask?", token="other")

    assert chat.model.seen[-1] == ["What did I ask?"]
    assert len(chat.history.saved[(1, "c1")]) == 2


def test_history_needs_a_valid_token(chat: Chat) -> None:
    assert chat.client.get("/api/chat/conversations").status_code == 401
    assert chat.call("GET", "/conversations", "forged").status_code == 401
    chat.users.error = DeliverandoForbiddenError("no")
    assert chat.call("GET", "/conversations/c1").status_code == 403


@pytest.mark.parametrize("restart", [True, False])
def test_assistant_remembers_a_conversation_continued_after_login(
    chat: Chat, restart: bool
) -> None:
    chat.ask("My name is Ana")
    if restart:
        chat.restart()

    chat.ask("Who am I then", token="login-2")

    assert chat.model.seen[-1] == ["My name is Ana", "Assistant reply.", "Who am I then"]


async def test_recall_keeps_whole_turns_and_names_uploads(chat: Chat) -> None:
    agent = chat.state.agent
    await agent.recall("c9", "t", [
        SavedMessage("1", "assistant", "cut off", NOW),
        SavedMessage("2", "user", "", NOW, attachment="s.xlsx"),
        SavedMessage("3", "assistant", "Read it.", NOW),
        SavedMessage("4", "user", "unanswered", NOW),
    ])
    state = await agent._graph.aget_state(
        {"configurable": {"thread_id": agent._thread_id("c9", "t")}}
    )
    turns = state.values["messages"]
    assert [type(m) for m in turns] == [HumanMessage, AIMessage]
    assert turns[0].content == '[Uploaded spreadsheet "s.xlsx" earlier.]'
    assert state.next == ()


def test_question_is_kept_when_the_assistant_fails(chat: Chat) -> None:
    async def fail(*_: Any, **__: Any) -> str:
        raise AgentExecutionError("no")

    chat.state.agent.invoke = fail
    assert chat.ask("Tell me a story").status_code == 502
    assert [m.role for m in chat.history.saved[(1, "c1")]] == ["user"]


@pytest.mark.parametrize("path", ["", "/stream"])
@pytest.mark.parametrize("broken", ["users", "history"])
def test_chat_answers_without_history(chat: Chat, path: str, broken: str) -> None:
    getattr(chat, broken).error = DatabaseError("down")

    reply = chat.ask("Tell me a story", path=path)

    assert reply.status_code == 200
    assert "Assistant reply." in reply.text
    for method, url in [("GET", ""), ("GET", "/c1"), ("DELETE", ""), ("DELETE", "/c1")]:
        assert chat.call(method, f"/conversations{url}").status_code == 503


def test_confirm_and_options_return_only_while_they_can_be_used(chat: Chat) -> None:
    options = {"field": "zone", "options": [{"value": "A", "label": "A"}]}
    chat.history.saved[(1, "c1")] = [
        SavedMessage("1", "user", "q", NOW),
        SavedMessage("2", "assistant", "Which?", NOW, suggestions=options),
        SavedMessage("3", "assistant", "Sure?", NOW, requires_confirmation=True,
                     suggestions=options),
    ]
    chat.state.agent.awaits_confirmation = lambda *_: True
    messages = chat.call("GET", "/conversations/c1").json()["messages"]
    assert "suggestions" not in messages[1]
    assert messages[2]["suggestions"] == options
    assert messages[2]["requires_confirmation"] is True

    chat.state.agent.awaits_confirmation = lambda *_: False  # expired
    messages = chat.call("GET", "/conversations/c1").json()["messages"]
    assert messages[2]["requires_confirmation"] is False


def test_deleting_clears_the_saved_copy_and_the_memory(chat: Chat) -> None:
    for conversation in ("c1", "c2", "c3"):
        chat.ask("My name is Ana", conversation)

    assert chat.call("DELETE", "/conversations/c1").status_code == 204
    assert set(chat.history.saved) == {(1, "c2"), (1, "c3")}
    chat.ask("Who am I", "c1")
    assert chat.model.seen[-1] == ["Who am I"]

    assert chat.call("DELETE", "/conversations").status_code == 204
    assert chat.history.saved == {}
    chat.ask("Who am I", "c2")
    assert chat.model.seen[-1] == ["Who am I"]


def test_feedback(chat: Chat) -> None:
    message_id = chat.ask("Tell me a story").json()["message_id"]
    url = f"/conversations/c1/messages/{message_id}/feedback"
    assert chat.call("PUT", url, json={"feedback": "up"}).status_code == 204
    assert chat.call("PUT", url, json={"feedback": None}).status_code == 204
    assert chat.call("PUT", url, json={"feedback": "x"}).status_code == 422
    assert chat.call("PUT", url, "other", json={"feedback": "up"}).status_code == 404


# --- who a token belongs to -------------------------------------------------


class TokenTable:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows, self.calls = rows, 0

    async def select(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        self.calls += 1
        assert sql.lstrip().startswith("SELECT")
        assert "revoked = 0" in sql and "BEARER" in sql
        return self.rows


async def _users(rows: list[dict[str, Any]], status: int) -> tuple[ChatbotUsers, TokenTable]:
    api = DeliverandoAPIService(
        make_settings(auth_validation_path=None),
        httpx.MockTransport(lambda request: httpx.Response(status, json=[])),
    )
    await api.open()
    table = TokenTable(rows)
    return ChatbotUsers(api, table), table  # type: ignore[arg-type]


async def test_a_token_is_looked_up_once_until_it_must_be_verified_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    users, table = await _users([{"user_id": 7}], 200)
    assert users.known("t") is None
    assert [await users.resolve("t"), await users.resolve("t")] == [7, 7]
    assert table.calls == 1

    monkeypatch.setattr(chatbot_users, "VERIFIED_SECONDS", 0)
    table.rows = []  # logged out since
    with pytest.raises(DeliverandoUnauthorizedError):
        await users.resolve("t")
    assert users.known("t") == 7


@pytest.mark.parametrize("rows, status", [([], 200), ([{"user_id": 7}], 401)])
async def test_a_token_must_pass_both_checks(rows: list[dict[str, Any]], status: int) -> None:
    users, _ = await _users(rows, status)
    with pytest.raises(DeliverandoUnauthorizedError):
        await users.resolve("t")


# --- the database -----------------------------------------------------------


class Cursor:
    def __init__(self, log: list[str], fail_on: str | None) -> None:
        self.log, self.fail_on = log, fail_on

    def __enter__(self) -> "Cursor":
        return self

    def __exit__(self, *_: Any) -> None: ...

    def execute(self, sql: str, params: Any = None) -> int:
        self.log.append(" ".join(sql.split()))
        if self.fail_on and self.fail_on in sql:
            raise pymysql.err.DataError(1406, "too long")
        return 1

    def fetchone(self) -> dict[str, Any]:
        return {"id": 5}


class Connection:
    def __init__(self, log: list[str], fail_on: str | None = None) -> None:
        self.log, self.fail_on = log, fail_on

    def cursor(self) -> Cursor:
        return Cursor(self.log, self.fail_on)

    def close(self) -> None:
        self.log.append("CLOSE")


async def test_only_chatbot_tables_are_written(monkeypatch: pytest.MonkeyPatch) -> None:
    log: list[str] = []
    monkeypatch.setattr(pymysql, "connect", lambda **_: Connection(log))
    history = ChatbotHistory(ChatbotDatabase(make_settings(db_host="h")))

    await history.add_question(1, "c", "m1", "q")
    await history.add_answer(1, "c", "m2", "a", NOW)
    await history.set_feedback(1, "c", "m2", "up")
    await history.delete(1, "c")

    written = [
        match[1] for line in log
        if (match := re.match(
            r"(?:CREATE TABLE IF NOT EXISTS|INSERT INTO|UPDATE|DELETE FROM) (\w+)", line
        ))
    ]
    assert len(written) == 8  # tables once, then two + two + one + one writes
    assert all(table.startswith("chatbot_") for table in written)
    assert not any(re.search(r"\b(ALTER|DROP|TRUNCATE)\b", line) for line in log)
    assert log.count("START TRANSACTION") == log.count("COMMIT") == 4
    assert all("REFERENCES users" not in table for table in TABLES)


async def test_a_failed_write_is_rolled_back(monkeypatch: pytest.MonkeyPatch) -> None:
    log: list[str] = []
    monkeypatch.setattr(
        pymysql, "connect", lambda **_: Connection(log, "INSERT INTO chatbot_messages")
    )
    history = ChatbotHistory(ChatbotDatabase(make_settings(db_host="h")))
    with pytest.raises(DatabaseError, match="chat history"):
        await history.add_question(1, "c", "m1", "q")
    assert "COMMIT" not in log
    assert log[-1] == "CLOSE"


async def test_an_unreachable_database_is_not_tried_for_every_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts: list[int] = []

    def refuse(**_: Any) -> Any:
        attempts.append(1)
        raise pymysql.OperationalError(2003, "unreachable")

    monkeypatch.setattr(pymysql, "connect", refuse)
    history = ChatbotHistory(ChatbotDatabase(make_settings(db_host="h")))
    for _ in range(3):
        with pytest.raises(DatabaseError):
            await history.conversations(1)
    assert len(attempts) == 1

    monkeypatch.setattr(chatbot_database.time, "monotonic", lambda: 1e12)
    with pytest.raises(DatabaseError):
        await history.conversations(1)
    assert len(attempts) == 2


def test_titles_are_one_short_line() -> None:
    assert title_of("  a\n b ") == "a b"
    assert len(title_of("x" * 200)) == TITLE_MAX_LENGTH
