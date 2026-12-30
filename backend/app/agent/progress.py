"""What the assistant is doing while it answers, for live status in the chat.

Steps are short codes; the web app turns them into translated text. They
come from the tools the agent actually calls, so the status shown is real.
"""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from typing import Any, Literal, TypeVar

from langgraph.config import get_stream_writer

Step = Literal[
    "understanding",
    "reading_file",
    "searching_shipments",
    "fetching_details",
    "validating",
    "loading_options",
    "updating_status",
    "creating_shipment",
    "creating_shipments",
    "preparing_answer",
]

TOOL_STEPS: dict[str, Step] = {
    "get_shipment_list": "searching_shipments",
    "get_latest_shipments": "searching_shipments",
    "get_shipment_status": "fetching_details",
    "get_shipment_details": "fetching_details",
    "get_shipment_tracking_history": "fetching_details",
    "get_shipment_status_counts": "searching_shipments",
    "get_failed_delivery_reasons": "searching_shipments",
    "analyze_shipments": "searching_shipments",
    "find_shipments": "searching_shipments",
    "get_trip_report": "searching_shipments",
    "get_operations_report": "searching_shipments",
    "get_shipment_records": "fetching_details",
    "get_delivery_attempts": "fetching_details",
    "get_shipment_trip": "fetching_details",
    "prepare_shipment_status_update": "validating",
    "prepare_shipment_creation": "validating",
    "prepare_shipments_from_upload": "validating",
    "get_field_options": "loading_options",
    # confirm_shipment_action reports its own step: it depends on the action.
}


@dataclass(frozen=True)
class Progress:
    step: Step
    done: int | None = None
    total: int | None = None

    def as_event(self) -> dict[str, Any]:
        event: dict[str, Any] = {"type": "status", **asdict(self)}
        return {key: value for key, value in event.items() if value is not None}


@dataclass(frozen=True)
class Reply:
    answer: str


def report_progress(step: Step, done: int | None = None, total: int | None = None) -> None:
    """Tell a streaming caller what a tool is doing; does nothing otherwise."""
    try:
        writer = get_stream_writer()
    except (RuntimeError, KeyError):
        # Called outside a graph run (tools used directly, as in tests).
        return
    writer(Progress(step, done, total))


T = TypeVar("T")

# Strong references, so a detached run is not garbage-collected mid-way.
_running: set[asyncio.Task[None]] = set()


async def run_detached(source: AsyncIterator[T]) -> AsyncIterator[T]:
    """Yield from `source`, which keeps running if the caller stops reading.

    A user closing the chat must not cancel the agent half way through
    creating shipments: the confirmation is already used up, so the rest
    would be lost silently. The run finishes; only its events are dropped.
    """
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    async def pump() -> None:
        try:
            async for item in source:
                queue.put_nowait(("item", item))
        except Exception as exc:  # handed to the reader, who re-raises it
            queue.put_nowait(("error", exc))
        else:
            queue.put_nowait(("end", None))

    task = asyncio.create_task(pump())
    _running.add(task)
    task.add_done_callback(_running.discard)
    while True:
        kind, value = await queue.get()
        if kind == "end":
            return
        if kind == "error":
            raise value
        yield value
