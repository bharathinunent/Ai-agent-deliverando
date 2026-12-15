"""Check every tool call's arguments before the tool runs.

Without this, LangChain hands the model its raw "Error invoking tool ...
Please fix the error and try again" text. The model then tends to guess a
corrected value or answer with something unrelated, instead of telling the
user that, say, the phone number they gave is wrong. Here the problems come
back as a list the model can repeat: which field, the value given, and what
a valid one looks like.
"""

from collections.abc import Awaitable, Callable
import json
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from pydantic import BaseModel, ValidationError

from app.tools.input_errors import describe_errors

INVALID_INPUT_ERROR = (
    "Some values the user gave are not valid. Tell the user exactly which "
    "ones are wrong, using each problem text, and ask them to correct only "
    "those. Do not guess or change the values yourself, and keep every other "
    "value they already gave."
)


def invalid_input_result(exc: ValidationError) -> dict[str, Any]:
    return {"ok": False, "error": INVALID_INPUT_ERROR, "invalid_fields": describe_errors(exc)}


class InputCheckMiddleware(AgentMiddleware):
    """Validate a tool call against the tool's schema; explain what is wrong."""

    def _check(self, request: ToolCallRequest) -> ToolMessage | None:
        tool = request.tool
        schema = getattr(tool, "args_schema", None) if tool is not None else None
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            return None
        args = request.tool_call.get("args") or {}
        try:
            schema.model_validate(args)
        except ValidationError as exc:
            return ToolMessage(
                content=json.dumps(invalid_input_result(exc), ensure_ascii=False, default=str),
                name=request.tool_call["name"],
                tool_call_id=request.tool_call["id"],
                status="error",
            )
        return None

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        return self._check(request) or handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        return self._check(request) or await handler(request)
