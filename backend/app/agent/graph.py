"""LangGraph-backed conversational shipment agent."""

from collections.abc import AsyncIterator, Sequence
import hashlib
import json
import logging
import re
from typing import Any, Literal
import uuid

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.context import AgentRuntimeContext
from app.agent.display import Block, DisplayStore
from app.agent.input_check import InputCheckMiddleware
from app.agent.intents import _words, needs_shipment_type
from app.agent.pending_actions import PendingActionStore
from app.agent.progress import TOOL_STEPS, Progress, Reply, Step
from app.agent.prompts import build_system_prompt
from app.agent.quick_actions import (
    QuickActions,
    cancelled_text,
    choice_language,
    done_text,
    only_asks_to_create,
    type_question,
    typed_choice,
)
from app.agent.quick_answers import (
    Language,
    QuickAnswers,
    QuickQuestion,
    _language,
    recognise,
    word,
)
from app.agent.quick_reports import Call, QuickReports, recognise_report
from app.agent.request_size import (
    RequestSizeMiddleware,
    open_more_reports,
    start_shipment_creation,
)
from app.agent.suggestions import SuggestionStore, Suggestions
from app.agent.uploads import UploadStore
from app.config import Settings
from app.services.chatbot_history import SavedMessage
from app.services.chatbot_users import ChatbotUsers
from app.services.deliverando_api import DeliverandoAPIService
from app.services.shipment_database import ShipmentDatabase
from app.services.shipment_sheet import ShipmentSheet
from app.tools.analysis_tools import create_analysis_tools
from app.tools.operations_tools import create_operations_tools
from app.tools.report_tools import ReportTools, create_report_tools
from app.tools.shipment_actions import (
    ShipmentActionTools,
    create_shipment_action_tools,
    shipment_type_options,
)
from app.tools.shipment_tools import ShipmentTools, create_shipment_tools

logger = logging.getLogger(__name__)

# A click on the Confirm / Cancel buttons under a prepared action.
ConfirmationChoice = Literal["confirm", "cancel"]
CONFIRM_TOOL = "confirm_shipment_action"
# Larger results are left out of what the model later sees of a quick answer.
MAX_REMEMBERED_RESULT = 1500


class AgentExecutionError(RuntimeError):
    """Raised when the agent cannot produce a response."""


class ShipmentAgent:
    """Maintains in-memory conversation state isolated by user and conversation.

    With `users`, state belongs to the user rather than to one access token, so
    a conversation goes on after the token is renewed or the user logs in again.
    """

    def __init__(
        self,
        settings: Settings,
        deliverando_api: DeliverandoAPIService,
        model: BaseChatModel | None = None,
        users: ChatbotUsers | None = None,
    ) -> None:
        self._users = users
        chat_model = model or _build_chat_model(settings)
        self._checkpointer = InMemorySaver()
        # Shared with the quick path, so both use the same cached lists.
        actions = ShipmentActionTools(deliverando_api)
        action_tools = create_shipment_action_tools(deliverando_api, actions)
        self._quick_actions = QuickActions(
            actions,
            can_update_status=settings.status_update_enabled,
            can_create=settings.shipment_create_enabled,
        )
        self._database = ShipmentDatabase(settings) if settings.reports_enabled else None
        reports = (
            ReportTools(deliverando_api, self._database)
            if self._database is not None
            else None
        )
        report_tools = (
            [
                *create_report_tools(reports),
                *create_analysis_tools(reports, self._database),
                *create_operations_tools(reports, self._database),
                open_more_reports,
            ]
            if reports is not None and self._database is not None
            else []
        )
        middleware: list[Any] = [InputCheckMiddleware()]
        if settings.shipment_create_enabled:
            action_tools = [*action_tools, start_shipment_creation]
        middleware.append(RequestSizeMiddleware(
            lambda creation, records: build_system_prompt(
                can_update_status=settings.status_update_enabled,
                can_create=settings.shipment_create_enabled,
                can_report=settings.reports_enabled,
                creation_rules=creation,
                record_rules=records,
            )))
        self._quick_answers = QuickAnswers(ShipmentTools(deliverando_api), reports)
        self._quick_reports = (
            QuickReports(ShipmentTools(deliverando_api), reports, self._database)
            if reports is not None and self._database is not None
            else None
        )
        self._graph = create_agent(
            model=chat_model,
            tools=[*create_shipment_tools(deliverando_api), *report_tools, *action_tools],
            system_prompt=build_system_prompt(
                can_update_status=settings.status_update_enabled,
                can_create=settings.shipment_create_enabled,
                can_report=settings.reports_enabled,
            ),
            context_schema=AgentRuntimeContext,
            middleware=middleware,
            checkpointer=self._checkpointer,
        )
        self._deliverando_api = deliverando_api
        self._can_create = settings.shipment_create_enabled
        self._pending_actions = PendingActionStore()
        self._uploads = UploadStore()
        self._suggestions = SuggestionStore()
        self._display = DisplayStore()
        self._last_turn: dict[str, str] = {}

    async def warm_up(self) -> None:
        """Open database connections before the first question needs them."""
        if self._database is not None:
            await self._database.warm_up()

    async def close(self) -> None:
        if self._database is not None:
            await self._database.close()

    async def invoke_with_upload(
        self,
        sheet: ShipmentSheet,
        message: str,
        conversation_id: str,
        access_token: str,
    ) -> str:
        """Answer a message that came with a spreadsheet of shipments."""
        return await _answer_of(
            self.stream(message, conversation_id, access_token, sheet=sheet)
        )

    async def invoke(
        self,
        message: str,
        conversation_id: str,
        access_token: str,
        *,
        choice: ConfirmationChoice | None = None,
    ) -> str:
        return await _answer_of(
            self.stream(message, conversation_id, access_token, choice=choice)
        )

    async def stream(
        self,
        message: str,
        conversation_id: str,
        access_token: str,
        *,
        sheet: ShipmentSheet | None = None,
        choice: ConfirmationChoice | None = None,
    ) -> AsyncIterator[Progress | Reply]:
        """Yield what the assistant is doing as it happens, then its reply.

        With a spreadsheet, the rows stay on the server for
        `prepare_shipments_from_upload`; the model is told only what was uploaded.

        `choice` is set when the user pressed Confirm or Cancel under the
        summary of a prepared action; `message` is then the button's text.
        Confirm runs `confirm_shipment_action` straight away for the action
        the previous reply prepared, and the result is worded in code; the
        model is asked only to explain a change that failed. Cancel drops the
        action, so nothing can confirm it any more. A typed "yes" or "cancel"
        right after the summary counts as the button.
        """
        thread_id = self._thread_id(conversation_id, access_token)
        config: Any = {"configurable": {"thread_id": thread_id}}
        previous_turn = self._last_turn.get(thread_id)
        turn_id = uuid.uuid4().hex
        self._last_turn[thread_id] = turn_id

        context = AgentRuntimeContext(
            access_token=access_token,
            deliverando_api=self._deliverando_api,
            thread_id=thread_id,
            turn_id=turn_id,
            pending_actions=self._pending_actions,
            uploads=self._uploads,
            suggestions=self._suggestions,
            display=self._display,
        )
        waiting = (
            self._pending_actions.prepared_in(thread_id, previous_turn)
            if previous_turn is not None
            else None
        )
        if choice is None and sheet is None and waiting is not None:
            choice = typed_choice(message)
        if choice is None and sheet is None:
            question = recognise(message, reports_enabled=self._database is not None)
            if question is not None:
                yield Progress(question.step)
                try:
                    answer = await self._answer_quickly(question, message, context, config)
                except Exception as exc:
                    raise _execution_failed(exc) from exc
                yield Reply(answer)
                return
            report = recognise_report(message) if self._quick_reports is not None else None
            if report is not None and self._quick_reports is not None:
                yield Progress(report.step)
                try:
                    found = await self._quick_reports.answer(report, context)
                    if found is not None:
                        await self._remember(config, message, found[0], _short(found[1]))
                except Exception as exc:
                    raise _execution_failed(exc) from exc
                if found is not None:
                    yield Reply(found[0])
                    return
            request = self._quick_actions.recognise(message, thread_id, previous_turn)
            if request is not None:
                yield Progress("validating")
                try:
                    done = await self._quick_actions.prepare(request, context)
                    if done is not None:
                        await self._remember(
                            config, message, done.answer, [(done.tool, done.args, done.result)]
                        )
                except Exception as exc:
                    raise _execution_failed(exc) from exc
                if done is not None:
                    yield Reply(done.answer)
                    return
            elif self._can_create and only_asks_to_create(message):
                yield Progress("loading_options")
                try:
                    types = await shipment_type_options(self._deliverando_api, access_token)
                    self._suggestions.put(thread_id, turn_id, types)
                    answer = type_question(types, message)
                    await self._remember(config, message, answer)
                except Exception as exc:
                    raise _execution_failed(exc) from exc
                yield Reply(answer)
                return

        if choice == "cancel":
            self._pending_actions.discard(thread_id)
            if waiting is not None:
                answer = cancelled_text(choice_language(message))
                try:
                    await self._remember(config, message, answer)
                except Exception as exc:
                    raise _execution_failed(exc) from exc
                yield Reply(answer)
                return
        confirmation_id = waiting if choice == "confirm" else None
        confirmed = (
            self._pending_actions.get(confirmation_id, thread_id)
            if confirmation_id is not None
            else None
        )
        graph_input: dict[str, Any] | None
        if confirmation_id is not None:
            try:
                await self._graph.aupdate_state(
                    config,
                    {
                        "messages": [
                            HumanMessage(content=message),
                            _confirm_call(confirmation_id),
                        ]
                    },
                    as_node="model",
                )
            except Exception as exc:
                raise _execution_failed(exc) from exc
            graph_input = None  # resume: the tools node runs the confirmation
        else:
            # Nothing to confirm (expired, or a typed message): the model answers.
            if sheet is not None:
                yield Progress("reading_file")
                self._uploads.put(thread_id, sheet)
                only_file = not message.strip()
                message = _upload_message(sheet, message)
                if only_file:
                    yield Progress("validating")
                    try:
                        done = await self._quick_actions.prepare_upload(
                            context, await self._language(config))
                        if done is not None:
                            await self._remember(
                                config, message, done.answer,
                                [(done.tool, done.args, done.result)],
                            )
                    except Exception as exc:
                        raise _execution_failed(exc) from exc
                    if done is not None:
                        yield Reply(done.answer)
                        return
            elif self._can_create and needs_shipment_type(message):
                # The type decides which details are needed, so it is asked
                # first, with the account's types as buttons.
                yield Progress("loading_options")
                types = await shipment_type_options(self._deliverando_api, access_token)
                self._suggestions.put(thread_id, turn_id, types)
                message = _type_question(types, message)
            yield Progress("understanding")
            graph_input = {"messages": [HumanMessage(content=message)]}
        tracker = _StepTracker()
        if confirmed is not None:
            try:
                # Stops once the change is sent, before the model is asked.
                async for mode, chunk in self._graph.astream(
                    graph_input,
                    context=context,
                    config=config,
                    stream_mode=["updates", "custom"],
                    interrupt_before=["model"],
                ):
                    for progress in tracker.read(mode, chunk):
                        yield progress
                text = done_text(
                    confirmed.kind,
                    confirmed.summary,
                    await self._last_result(config),
                    choice_language(message),
                )
                if text is not None:
                    await self._graph.aupdate_state(
                        config, {"messages": [AIMessage(content=text)]}, as_node="model"
                    )
            except Exception as exc:
                raise _execution_failed(exc) from exc
            if text is not None:
                yield Reply(text)
                return
            # It failed: go on to the model, which explains why.
        try:
            async for mode, chunk in self._graph.astream(
                graph_input,
                context=context,
                config=config,
                stream_mode=["updates", "custom"],
            ):
                for progress in tracker.read(mode, chunk):
                    yield progress
        except Exception as exc:
            raise _execution_failed(exc) from exc

        if tracker.last_reply is None:
            raise AgentExecutionError("The assistant returned no response.")
        answer = _plain_text(_message_text(tracker.last_reply.content)).strip()
        if not answer:
            raise AgentExecutionError("The assistant returned an empty response.")
        yield Reply(answer)

    async def _answer_quickly(
        self,
        question: QuickQuestion,
        message: str,
        context: AgentRuntimeContext,
        config: Any,
    ) -> str:
        """Answer without the model, and remember it for follow-up questions."""
        result = await self._quick_answers.read(question, context)
        answer = word(question, result)
        await self._remember(
            config, message, answer, _short([(question.tool, question.args, result)])
        )
        return answer

    async def _remember(
        self,
        config: Any,
        message: str,
        answer: str,
        calls: Sequence[Call] = (),
    ) -> None:
        """Add a turn answered in code to the conversation the model sees.

        `calls` are the tools that were run, with their arguments and results.
        """
        turn: list[Any] = [HumanMessage(content=message)]
        requests, results = [], []
        for name, args, result in calls:
            call_id = f"quick-{uuid.uuid4().hex[:12]}"
            given = {k: v for k, v in args.items() if v is not None}
            requests.append({"name": name, "args": given, "id": call_id, "type": "tool_call"})
            content = json.dumps(result, ensure_ascii=False, default=str)
            results.append(ToolMessage(content=content, name=name, tool_call_id=call_id))
        if requests:
            turn += [AIMessage(content="", tool_calls=requests), *results]
        turn.append(AIMessage(content=answer))
        await self._graph.aupdate_state(config, {"messages": turn}, as_node="model")

    async def _language(self, config: Any) -> Language:
        """The language the user last wrote in; a file alone does not say."""
        state = await self._graph.aget_state(config)
        for message in reversed(state.values.get("messages") or []):
            if isinstance(message, HumanMessage):
                return _language(set(_words(_message_text(message.content))))
        return "en"

    async def _last_result(self, config: Any) -> dict[str, Any]:
        """The result of the tool that ran last; empty if it cannot be read."""
        state = await self._graph.aget_state(config)
        messages = state.values.get("messages") or []
        if not messages or not isinstance(messages[-1], ToolMessage):
            return {}
        try:
            result = json.loads(_message_text(messages[-1].content))
        except ValueError:
            return {}
        return result if isinstance(result, dict) else {}

    def _thread_id(self, conversation_id: str, access_token: str) -> str:
        user_id = self._users.known(access_token) if self._users is not None else None
        owner = access_token if user_id is None else f"user:{user_id}"
        return _thread_id(conversation_id, owner)

    async def remembers(self, conversation_id: str, access_token: str) -> bool:
        """Whether this conversation is still in memory."""
        thread_id = self._thread_id(conversation_id, access_token)
        return await self._checkpointer.aget_tuple(
            {"configurable": {"thread_id": thread_id}}
        ) is not None

    async def recall(
        self,
        conversation_id: str,
        access_token: str,
        messages: Sequence[SavedMessage],
    ) -> None:
        """Put a saved conversation back in memory, so the user can continue it.

        Only what was said comes back. An action that was waiting for
        confirmation does not: it has to be prepared again.
        """
        turns: list[Any] = [
            HumanMessage(content=_saved_question(m))
            if m.role == "user"
            else AIMessage(content=m.text)
            for m in messages
        ]
        # From a question to an answer; a question left unanswered is dropped.
        while turns and not isinstance(turns[0], HumanMessage):
            turns.pop(0)
        while turns and not isinstance(turns[-1], AIMessage):
            turns.pop()
        if turns:
            thread_id = self._thread_id(conversation_id, access_token)
            await self._graph.aupdate_state(
                {"configurable": {"thread_id": thread_id}},
                {"messages": turns},
                as_node="model",
            )

    async def forget_conversation(
        self, conversation_id: str, access_token: str
    ) -> None:
        """Drop everything held for a conversation the user deleted.

        Its messages, any prepared action (which can then no longer be
        confirmed), an uploaded file and the latest answer's options and data.
        Only the caller's own conversation can be reached: the thread id is
        derived from their token. Unknown conversations are ignored.
        """
        thread_id = self._thread_id(conversation_id, access_token)
        await self._checkpointer.adelete_thread(thread_id)
        self._pending_actions.discard(thread_id)
        self._quick_actions.forget(thread_id)
        self._uploads.forget(thread_id)
        self._suggestions.forget(thread_id)
        self._display.forget(thread_id)
        self._last_turn.pop(thread_id, None)

    def suggestions_for(
        self, conversation_id: str, access_token: str
    ) -> Suggestions | None:
        """Options to pick from that the latest reply offers, if any.

        None while a prepared action awaits confirmation: then the choice is
        Confirm or Cancel, not a value.
        """
        thread_id = self._thread_id(conversation_id, access_token)
        turn_id = self._last_turn.get(thread_id)
        if turn_id is None or self.awaits_confirmation(conversation_id, access_token):
            return None
        return self._suggestions.get(thread_id, turn_id)

    def display_for(self, conversation_id: str, access_token: str) -> list[Block]:
        """Cards and tables of the shipment data behind the latest reply."""
        thread_id = self._thread_id(conversation_id, access_token)
        turn_id = self._last_turn.get(thread_id)
        return [] if turn_id is None else self._display.get(thread_id, turn_id)

    def awaits_confirmation(self, conversation_id: str, access_token: str) -> bool:
        """Whether the latest reply in this conversation prepared an action to confirm."""
        thread_id = self._thread_id(conversation_id, access_token)
        turn_id = self._last_turn.get(thread_id)
        return turn_id is not None and self._pending_actions.prepared_in_turn(
            thread_id, turn_id
        )


class _StepTracker:
    """Turns graph stream chunks into progress steps, without repeats."""

    def __init__(self) -> None:
        self.last_reply: AIMessage | None = None
        self._open_calls: set[str] = set()
        self._last_step: Step | None = None

    def read(self, mode: str, chunk: Any) -> list[Progress]:
        if mode == "custom":
            return self._emit(chunk) if isinstance(chunk, Progress) else []
        steps: list[Progress] = []
        for update in chunk.values() if isinstance(chunk, dict) else ():
            for message in _update_messages(update):
                steps.extend(self._read_message(message))
        return steps

    def _read_message(self, message: Any) -> list[Progress]:
        if isinstance(message, AIMessage):
            self.last_reply = message
            steps: list[Progress] = []
            for call in message.tool_calls:
                if call.get("id"):
                    self._open_calls.add(call["id"])
                step = TOOL_STEPS.get(call["name"])
                if step is not None:
                    steps.extend(self._emit(Progress(step)))
            return steps
        if isinstance(message, ToolMessage):
            self._open_calls.discard(message.tool_call_id)
            # The model reads the results once every tool it called is done.
            if not self._open_calls:
                return self._emit(Progress("preparing_answer"))
        return []

    def _emit(self, progress: Progress) -> list[Progress]:
        # Counted steps repeat on purpose: each one moves the count on.
        if progress.step == self._last_step and progress.total is None:
            return []
        self._last_step = progress.step
        return [progress]


def _confirm_call(confirmation_id: str) -> AIMessage:
    """The tool call the model would make for a "yes" to `confirmation_id`."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": CONFIRM_TOOL,
                "args": {"confirmation_id": confirmation_id},
                "id": f"confirm-{uuid.uuid4().hex[:12]}",
                "type": "tool_call",
            }
        ],
    )


def _update_messages(update: Any) -> list[Any]:
    messages = update.get("messages") if isinstance(update, dict) else None
    return messages if isinstance(messages, list) else []


async def _answer_of(events: AsyncIterator[Progress | Reply]) -> str:
    async for event in events:
        if isinstance(event, Reply):
            return event.answer
    raise AgentExecutionError("The assistant returned no response.")


def _execution_failed(exc: Exception) -> AgentExecutionError:
    if isinstance(exc, AgentExecutionError):
        return exc
    # Provider errors (billing, auth, model name) carry an actionable
    # message and no user data, so log it; other errors log type only.
    detail = (
        getattr(exc, "message", None) or str(exc)
        if type(exc).__module__.split(".")[0]
        in {"anthropic", "langchain_anthropic", "groq", "langchain_groq"}
        or "Anthropic" in type(exc).__name__
        else None
    )
    logger.error(
        "LangGraph execution failed (%s)%s",
        type(exc).__name__,
        f": {detail}" if detail else ".",
    )
    return AgentExecutionError("The assistant could not complete the request.")


def _short(calls: Sequence[Call]) -> Sequence[Call]:
    """The calls if they are small enough to send with every later question."""
    size = sum(len(json.dumps(c[2], ensure_ascii=False, default=str)) for c in calls)
    return calls if size <= MAX_REMEMBERED_RESULT else ()


def _upload_message(sheet: ShipmentSheet, message: str) -> str:
    rows = len(sheet.rows)
    note = (
        f'[Uploaded spreadsheet "{sheet.file_name}": {rows} shipment '
        f"row{'s' if rows != 1 else ''}. Columns read: {', '.join(sheet.columns)}."
    )
    if sheet.ignored_columns:
        note += f" Columns ignored: {', '.join(sheet.ignored_columns)}."
    note += "]"
    return f"{note}\n{message.strip() or 'Create the shipments in this file.'}"


def _saved_question(message: SavedMessage) -> str:
    if message.attachment is None:
        return message.text
    return (
        f'[Uploaded spreadsheet "{message.attachment}" earlier.]\n{message.text}'
    ).strip()


def _type_question(types: Suggestions, message: str) -> str:
    names = ", ".join(option.label for option in types.options)
    return (
        f"[Shipment types the user can choose, shown to them as buttons: {names}. "
        "They have not said which type. Ask which one they want, with a few "
        "words on what each is for, and wait for the answer before asking for "
        "the shipment details, which depend on the type.]\n" + message
    )


def _thread_id(conversation_id: str, owner: str) -> str:
    """`owner` is the access token, or `user:<id>` once the user is known."""
    user_scope = hashlib.sha256(owner.encode("utf-8")).hexdigest()
    return hashlib.sha256(f"{user_scope}:{conversation_id}".encode("utf-8")).hexdigest()


def _build_chat_model(settings: Settings) -> BaseChatModel:
    if settings.llm_provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0,
        )
    return ChatAnthropic(
        model_name=settings.claude_model,
        api_key=settings.anthropic_api_key,
        temperature=0,
    )


_MARKDOWN_EMPHASIS = re.compile(r"(\*\*|__)(.+?)\1")
_MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+", re.MULTILINE)


def _plain_text(text: str) -> str:
    """The chat widget renders plain text, so drop bold markers and headings."""
    return _MARKDOWN_HEADING.sub("", _MARKDOWN_EMPHASIS.sub(r"\2", text))


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    return ""
