"""Shipment data shown as cards, tables and timelines under the assistant's reply.

The tools' results are turned into display blocks here, in code, so what the
user sees is exactly what Deliverando returned and does not depend on how the
model words its answer. The model is told the data is shown, and keeps its
text short. Every block has a `kind`:

- `shipment`: one shipment (number, status, fields);
- `shipments`: a list, as a table (columns, rows, total);
- `history`: status changes of one shipment, as a timeline (events);
- `review`: a prepared change to confirm (action, fields, rows, problems);
- `result`: what a confirmed change did (action, fields, rows, problems);
- `page`: only a link to the web app page with more (page, shipment number),
  for answers given as text.

Field keys are fixed names the web app translates (`customerOrder`, `zone`...).
"""

from dataclasses import dataclass, field
import time
from typing import Any

Block = dict[str, Any]
Scalar = str | int | float | bool

DISPLAY_TTL_SECONDS = 30 * 60
MAX_BLOCKS_PER_ANSWER = 4
MAX_ROWS = 50
_MAX_CONVERSATIONS = 2000

_LIST_COLUMNS = (
    ("shipmentId", "shipmentId"),
    ("status", "statusEn"),
    ("customerOrder", "customerOrder"),
    ("deliveryDate", "deliveryDateString"),
    ("zone", "addressStateZone"),
)
_BULK_COLUMNS = ("row", "type", "customerOrder", "recipient", "zone", "packages",
                 "pickupDate")
_CREATED_COLUMNS = ("row", "shipmentId", "customerOrder")
_STATUS_REVIEW_KEYS = ("shipmentId", "currentStatus", "newStatus", "reason",
                       "description", "deliveredPerson", "driverName",
                       "transportProviderName", "updateTime", "note")


def _scalar(value: Any) -> Scalar | None:
    if isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return None


def _joined(*parts: Any, sep: str = ", ") -> str | None:
    text = sep.join(str(p).strip() for p in parts if _scalar(p) not in (None, ""))
    return text or None


def _fields(pairs: list[tuple[str, Any]]) -> list[dict[str, Scalar]]:
    out = []
    for key, value in pairs:
        value = _scalar(value)
        if value is not None:
            out.append({"key": key, "value": value})
    return out


def _first(record: dict[str, Any], *keys: str) -> Any:
    return next((record[k] for k in keys if _scalar(record.get(k)) is not None), None)


# --------------------------------------------------------------------------- #
# Read results
# --------------------------------------------------------------------------- #


def shipment_block(record: dict[str, Any]) -> Block:
    """One shipment, from get_shipment_status or get_shipment_details."""
    start, end = record.get("deliveryStartTime"), record.get("deliveryEndTime")
    window = f"{start}-{end}" if _scalar(start) and _scalar(end) else None
    return {
        "kind": "shipment",
        "shipment_id": _scalar(record.get("shipmentId")),
        "status": _scalar(_first(record, "statuslabel", "statusEn", "statusLabel")),
        "fields": _fields([
            ("customerOrder", record.get("customerOrder")),
            ("shipmentType", record.get("shipmentType")),
            ("shipperName", _first(record, "shipperName", "companyShortName")),
            ("recipient", _joined(record.get("recpName"), record.get("recpLastName"),
                                  sep=" ")),
            ("company", record.get("recpCompanyName")),
            ("phone", record.get("recpNotificationPhone")),
            ("email", record.get("recpNotificationEmail")),
            ("address", _joined(record.get("address"),
                                record.get("addressAdditionalLine"),
                                record.get("addressCity"))),
            ("zone", record.get("addressZone")),
            ("state", record.get("addressState")),
            ("packages", record.get("numberOfPackages")),
            ("deliverDate", record.get("deliverDate")),
            ("deliveryDate", record.get("deliveryDateString")),
            ("deliveryWindow", window),
            ("attempts", record.get("deliverAttempts")),
            ("failedReason", _first(record, "failedCodeDescription", "failedDescription")),
            ("statusChangeReason", record.get("statusChangeReason")),
            ("customerRef1", record.get("customerRef1")),
            ("customerRef2", record.get("customerRef2")),
            ("instructions", record.get("splDeliveryInstructions")),
            ("updated", record.get("updatedDateString")),
        ]),
    }


def shipments_block(data: dict[str, Any]) -> Block:
    """A list, from get_shipment_list or get_latest_shipments."""
    shipments = [s for s in data.get("shipments") or [] if isinstance(s, dict)]
    columns = [name for name, source in _LIST_COLUMNS
               if any(_scalar(s.get(source)) is not None for s in shipments)]
    sources = dict(_LIST_COLUMNS)
    rows = [{name: _scalar(s.get(sources[name])) for name in columns}
            for s in shipments[:MAX_ROWS]]
    return {
        "kind": "shipments",
        "columns": columns,
        "rows": rows,
        "total": data.get("totalCount") if isinstance(data.get("totalCount"), int)
        else len(shipments),
    }


def history_block(data: dict[str, Any]) -> Block:
    """Status changes of one shipment, from get_shipment_tracking_history."""
    events = []
    for event in data.get("events") or []:
        if not isinstance(event, dict):
            continue
        events.append({
            "status": _scalar(_first(event, "statusEn", "statusCl")),
            "time": _scalar(event.get("updatedDateString")),
            "fields": _fields([
                ("attempts", event.get("deliveryAttempts")),
                ("failedReason", event.get("failedDescription")),
                ("nextDeliveryDate", event.get("nextDeliveryDate")),
                ("updatedBy", event.get("updatedBy")),
            ]),
        })
    return {"kind": "history", "shipment_id": _scalar(data.get("shipmentId")),
            "events": events}


def page_block(page: str, shipment_id: Any = None) -> Block:
    """A link to a web app page: shipment, trips, drivers or uploads."""
    return {"kind": "page", "page": page, "shipment_id": _scalar(shipment_id)}


def read_block(tool_name: str, result: dict[str, Any]) -> Block | None:
    """The block for a read tool's successful result, if it has one."""
    data = result.get("data") if result.get("ok") else None
    if not isinstance(data, dict):
        return None
    if tool_name in {"get_shipment_status", "get_shipment_details"}:
        return shipment_block(data)
    if tool_name in {"get_shipment_list", "get_latest_shipments"}:
        return shipments_block(data)
    if tool_name == "get_shipment_tracking_history":
        return history_block(data)
    if tool_name in {"get_delivery_attempts", "get_shipment_trip", "get_shipment_records"}:
        return page_block("shipment", data.get("shipmentId"))
    return None


# --------------------------------------------------------------------------- #
# Changes: what to confirm, and what happened
# --------------------------------------------------------------------------- #


def _problems(items: Any) -> list[dict[str, Scalar]]:
    return [
        {"row": item.get("row"), "error": str(item.get("error") or "")}
        for item in (items or [])[:MAX_ROWS]
        if isinstance(item, dict)
    ]


def _table(items: Any, columns: tuple[str, ...]) -> tuple[list[str], list[dict]]:
    rows = [i for i in (items or []) if isinstance(i, dict)][:MAX_ROWS]
    used = [c for c in columns if any(_scalar(r.get(c)) is not None for r in rows)]
    return used, [{c: _scalar(r.get(c)) for c in used} for r in rows]


def review_block(action: str, summary: dict[str, Any]) -> Block:
    """A prepared change, shown in full so the user sees what they confirm."""
    block: Block = {"kind": "review", "action": action}
    if action == "update_shipment_status":
        block["fields"] = _fields([(k, summary.get(k)) for k in _STATUS_REVIEW_KEYS])
    elif action == "create_shipment":
        block["fields"] = _fields(list(summary.items()))
    else:  # shipments from a file
        block["fields"] = _fields([(k, summary.get(k)) for k in
                                   ("file", "rowsInFile", "ready", "withProblems")])
        if isinstance(summary.get("shipment"), dict):
            block["fields"] += _fields(list(summary["shipment"].items()))
        block["columns"], block["rows"] = _table(summary.get("shipments"), _BULK_COLUMNS)
        block["problems"] = _problems(summary.get("problems"))
    return block


def result_block(action: str, result: dict[str, Any]) -> Block | None:
    """What a confirmed change did; failures are left to the text answer."""
    data = result.get("data")
    if not isinstance(data, dict):
        return None
    block: Block = {"kind": "result", "action": action, "ok": bool(result.get("ok"))}
    if action == "create_shipments_from_upload":
        block["fields"] = _fields([(k, data.get(k)) for k in ("file", "created", "failed")])
        block["columns"], block["rows"] = _table(data.get("createdShipments"),
                                                 _CREATED_COLUMNS)
        block["problems"] = _problems(data.get("failedRows"))
    else:
        block["fields"] = _fields([(k, data.get(k)) for k in
                                   ("shipmentId", "customerOrder", "activated", "message")])
    return block


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #


@dataclass
class _Entry:
    turn_id: str
    blocks: list[Block] = field(default_factory=list)
    created_at: float = field(default_factory=time.monotonic)


def _links_to(block: Block, page: Block) -> bool:
    """Whether `block` already leads to the page that `page` links to."""
    if block["kind"] == "page":
        return block == page
    return (
        block["kind"] in {"shipment", "history"} and page["page"] == "shipment"
        and str(block.get("shipment_id")) == str(page["shipment_id"])
    )


class DisplayStore:
    """In-memory, the latest turn's blocks per conversation thread."""

    def __init__(self, ttl_seconds: float = DISPLAY_TTL_SECONDS) -> None:
        self._ttl = ttl_seconds
        self._entries: dict[str, _Entry] = {}

    def add(self, thread_id: str, turn_id: str, block: Block) -> None:
        entry = self._entries.get(thread_id)
        if entry is None or entry.turn_id != turn_id:
            self._purge()
            entry = self._entries[thread_id] = _Entry(turn_id)
        if block["kind"] == "review":
            # Prepared again in the same turn: only the latest version counts.
            entry.blocks = [b for b in entry.blocks if b["kind"] != "review"]
        # A card of the same shipment has the link already.
        if block["kind"] == "page" and any(_links_to(b, block) for b in entry.blocks):
            return
        entry.blocks = [
            b for b in entry.blocks if b["kind"] != "page" or not _links_to(block, b)]
        entry.blocks.append(block)
        del entry.blocks[:-MAX_BLOCKS_PER_ANSWER]

    def get(self, thread_id: str, turn_id: str) -> list[Block]:
        entry = self._entries.get(thread_id)
        if entry is None or entry.turn_id != turn_id:
            return []
        if time.monotonic() - entry.created_at > self._ttl:
            del self._entries[thread_id]
            return []
        return list(entry.blocks)

    def forget(self, thread_id: str) -> None:
        self._entries.pop(thread_id, None)

    def _purge(self) -> None:
        cutoff = time.monotonic() - self._ttl
        for key in [k for k, v in self._entries.items() if v.created_at < cutoff]:
            del self._entries[key]
        while len(self._entries) >= _MAX_CONVERSATIONS:
            del self._entries[next(iter(self._entries))]
