"""Send long instructions and rarely used tools only when they are needed.

They are most of every request to the model, which costs time and uses up the
provider's tokens-per-minute limit. A conversation starts without them; they
are added, and stay, once a message hints at creating a shipment or the model
asks for them by calling `start_shipment_creation`. So a request the word list
misses costs one extra step instead of being refused. The tools for records,
trips and operations work the same way, opened by `open_more_reports`.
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


MORE_REPORTS_TOOL = "open_more_reports"
RECORD_TOOLS = {"get_shipment_records", "get_trip_report", "get_operations_report"}
_RECORD_HINTS = set(
    "photo photos picture signature signed received receive receiver proof scanned scan "
    "scans edited edits rescheduled reschedule trips cost costs distance score scores "
    "licence licences license licenses inspection expire expires expiring notification "
    "notifications refused rejected rows "
    "foto fotos firma recibio recibido comprobante escaneado escaneados escaneo editado "
    "reprogramado reprogramo viajes costo costos distancia puntaje puntajes licencia "
    "licencias inspeccion vence vencen vencer notificacion notificaciones filas".split()
)


@tool(MORE_REPORTS_TOOL)
def open_more_reports() -> dict[str, Any]:
    """Call for: who received a shipment, delivery photos, package scans, edits
    (old address or date), trips (number, distance, cost), driver scores,
    expiring documents, failed notifications, file upload errors."""
    return {"ok": True, "next_step": "The tools for these reports are now available."}


def needs_records(messages: list[Any]) -> bool:
    return _hinted(messages, _RECORD_HINTS, RECORD_TOOLS | {MORE_REPORTS_TOOL})


def needs_creation(messages: list[Any]) -> bool:
    return _hinted(messages, _HINTS, CREATION_TOOLS | {START_TOOL})


def _hinted(messages: list[Any], hints: set[str], tools: set[str]) -> bool:
    for message in messages:
        if isinstance(message, HumanMessage):
            text = message.content if isinstance(message.content, str) else ""
            if hints & set(_words(text)):
                return True
        elif isinstance(message, AIMessage):
            if any(c["name"] in tools for c in message.tool_calls):
                return True
    return False


class RequestSizeMiddleware(AgentMiddleware):
    def __init__(self, prompt: Callable[[bool, bool], str]) -> None:
        """`prompt(creation, records)` gives the instructions with those rules."""
        super().__init__()
        self._prompts = {
            (creation, records): prompt(creation, records)
            for creation in (True, False) for records in (True, False)
        }

    def _sized(self, request: ModelRequest) -> ModelRequest:
        creation = needs_creation(request.messages)
        records = needs_records(request.messages)
        hidden = {START_TOOL} if creation else CREATION_TOOLS
        hidden = hidden | ({MORE_REPORTS_TOOL} if records else RECORD_TOOLS)
        tools = [
            t for t in request.tools
            if not (isinstance(t, BaseTool) and t.name in hidden)
        ]
        return request.override(
            tools=tools, system_message=SystemMessage(self._prompts[creation, records])
        )

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return handler(self._sized(request))

    async def awrap_model_call(
        self, request: Any, handler: Callable[[Any], Awaitable[Any]]
    ) -> Any:
        return await handler(self._sized(request))
