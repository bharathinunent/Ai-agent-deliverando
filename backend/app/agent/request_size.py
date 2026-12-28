"""Send the long instructions for creating shipments only when they are needed.

They are most of every request to the model, which costs time and uses up the
provider's tokens-per-minute limit. A conversation starts without them; they
are added, and stay, once a message hints at creating a shipment or the model
asks for them by calling `start_shipment_creation`. So a request the word list
misses costs one extra step instead of being refused.
"""

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool

from app.agent.intents import _CREATE_WORDS, _words

START_TOOL = "start_shipment_creation"
CREATION_TOOLS = {"prepare_shipment_creation", "prepare_shipments_from_upload"}
_HINTS = _CREATE_WORDS | {
    "creating", "creation", "creacion", "creando", "add", "agregar", "send", "sending",
    "ship", "enviar", "envia", "enviame", "mandar", "manda", "despachar", "another",
    "otro", "otra", "upload", "uploaded", "file", "archivo", "excel", "csv",
    "spreadsheet", "planilla",
}


@tool(START_TOOL)
def start_shipment_creation() -> dict[str, Any]:
    """Call when the user wants to create or send a new shipment."""
    return {"ok": True, "next_step": "The creation tools and rules are now available."}


def needs_creation(messages: list[Any]) -> bool:
    for message in messages:
        if isinstance(message, HumanMessage):
            text = message.content if isinstance(message.content, str) else ""
            if _HINTS & set(_words(text)):
                return True
        elif isinstance(message, AIMessage):
            if any(c["name"] in CREATION_TOOLS | {START_TOOL} for c in message.tool_calls):
                return True
    return False


class RequestSizeMiddleware(AgentMiddleware):
    def __init__(self, short_prompt: str) -> None:
        super().__init__()
        self._short_prompt = short_prompt

    def _sized(self, request: ModelRequest) -> ModelRequest:
        full = needs_creation(request.messages)
        hidden = {START_TOOL} if full else CREATION_TOOLS
        tools = [
            t for t in request.tools
            if not (isinstance(t, BaseTool) and t.name in hidden)
        ]
        if full:
            return request.override(tools=tools)
        return request.override(
            tools=tools, system_message=SystemMessage(self._short_prompt)
        )

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return handler(self._sized(request))

    async def awrap_model_call(
        self, request: Any, handler: Callable[[Any], Awaitable[Any]]
    ) -> Any:
        return await handler(self._sized(request))
