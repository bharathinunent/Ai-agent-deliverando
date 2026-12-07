"""LangGraph-backed conversational shipment agent."""

import hashlib
import logging
import re
from typing import Any
import uuid

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.context import AgentRuntimeContext
from app.agent.pending_actions import PendingActionStore
from app.agent.prompts import build_system_prompt
from app.config import Settings
from app.services.deliverando_api import DeliverandoAPIService
from app.tools.shipment_actions import create_shipment_action_tools
from app.tools.shipment_tools import create_shipment_tools

logger = logging.getLogger(__name__)


class AgentExecutionError(RuntimeError):
    """Raised when the agent cannot produce a response."""


class ShipmentAgent:
    """Maintains in-memory conversation state isolated by user and conversation."""

    def __init__(
        self,
        settings: Settings,
        deliverando_api: DeliverandoAPIService,
        model: BaseChatModel | None = None,
    ) -> None:
        chat_model = model or _build_chat_model(settings)
        action_tools = create_shipment_action_tools(deliverando_api)
        self._graph = create_agent(
            model=chat_model,
            tools=[*create_shipment_tools(deliverando_api), *action_tools],
            system_prompt=build_system_prompt(
                can_update_status=settings.status_update_enabled,
                can_create=settings.shipment_create_enabled,
            ),
            context_schema=AgentRuntimeContext,
            checkpointer=InMemorySaver(),
        )
        self._deliverando_api = deliverando_api
        self._pending_actions = PendingActionStore()

    async def invoke(
        self,
        message: str,
        conversation_id: str,
        access_token: str,
    ) -> str:
        user_scope = hashlib.sha256(access_token.encode("utf-8")).hexdigest()
        thread_id = hashlib.sha256(
            f"{user_scope}:{conversation_id}".encode("utf-8")
        ).hexdigest()
        context = AgentRuntimeContext(
            access_token=access_token,
            deliverando_api=self._deliverando_api,
            thread_id=thread_id,
            turn_id=uuid.uuid4().hex,
            pending_actions=self._pending_actions,
        )
        try:
            result = await self._graph.ainvoke(
                {"messages": [HumanMessage(content=message)]},
                context=context,
                config={"configurable": {"thread_id": thread_id}},
            )
        except Exception as exc:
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
            raise AgentExecutionError(
                "The assistant could not complete the request."
            ) from exc

        messages = result.get("messages", [])
        if not messages:
            raise AgentExecutionError("The assistant returned no response.")
        answer = _plain_text(_message_text(messages[-1].content))
        if not answer.strip():
            raise AgentExecutionError("The assistant returned an empty response.")
        return answer.strip()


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
