"""Flexible shipment questions, without giving the model access to SQL.

The model fills in a form: what to measure, how to group it, which filters to
apply. Every choice maps to a fixed piece of SQL below; names the user gives (a
zone, a shipper) are looked up and become ids; dates and ids are bound
parameters. Every query is limited to the user's own shippers.
"""

import asyncio
from datetime import date, timedelta
import difflib
from typing import Any, Literal
import unicodedata

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolRuntime
from pydantic import Field, model_validator

from app.agent.context import AgentRuntimeContext
from app.agent.display import shipments_block
from app.services.shipment_database import ShipmentDatabase
from app.tools import report_tools
from app.tools.operations_tools import DISTANCE_M, HAS_POSITION
from app.tools.report_tools import (
    FAILED_STATUS_ID,
    MAX_RANGE_DAYS,
    DateRangeInput,
    ReportTools,
    _answer,
    _plain,
    _ReportError,
)

MAX_GROUPS = 50
MAX_LISTED = 50
LISTED_TO_MODEL = 10  # the user sees them all in the table

Status = Literal[
    "activated", "assigned_to_route", "awarded", "out_for_delivery", "delivered",
    "partially_delivered", "failed", "returned", "cancelled", "lost_or_damaged",
    "aborted_by_carrier", "rejected_at_pickup", "on_hold", "in_transit",
    "received_at_hub", "dispatched", "handed_to_carrier", "available_for_pickup",
    "picked_up_at_store",
]
_STATUS_IDS = {name: i for i, name in enumerate(Status.__args__, start=1)}
# Statuses after which nothing more is expected to be delivered.
_FINISHED = tuple(_STATUS_IDS[s] for s in (
    "delivered", "partially_delivered", "returned", "cancelled", "lost_or_damaged",
    "aborted_by_carrier", "rejected_at_pickup", "picked_up_at_store"))

Measure = Literal[
    "shipments", "packages", "weight_kg", "delivered_percent", "first_attempt_percent",
    "delivery_hours", "failed_deliveries",
]
Group = Literal[
    "status", "shipper", "region", "zone", "shipment_type", "driver",
    "failure_reason", "attempts", "source", "day", "weekday", "month",
]
Source = Literal["api", "file_upload", "manual"]
_TIME_GROUPS = {"day", "month"}

_VALUES = {
    "shipments": "COUNT(*)",
    "packages": "SUM(s.NUMBER_OF_PACKAGES)",
    "delivered_percent": "ROUND(100 * SUM(s.STATUS = 5) / COUNT(*), 1)",
    "weight_kg": "ROUND(SUM(s.WEIGHT), 1)",
    "first_attempt_percent": "ROUND(100 * SUM(s.DELIVERY_ATTEMPTS = 1) / COUNT(*), 1)",
    "delivery_hours": "ROUND(AVG(TIMESTAMPDIFF(MINUTE, s.CREATED_DT, done.UPDATED_DT)) / 60, 1)",
    "failed_deliveries": "COUNT(*)",
}
_NOTES = {
    "packages": "Total number of packages.",
    "delivered_percent": "Percent of the shipments whose status is Delivered.",
    "weight_kg": "Total weight in kg.",
    "first_attempt_percent": "Percent of the delivered shipments that needed one attempt.",
    "delivery_hours": "Average hours from creating a shipment to marking it Delivered.",
    "failed_deliveries": "Failed delivery attempts, by delivery date.",
}
OVERDUE_NOTE = "Overdue: the delivery date has passed and the shipment is not finished."

# How the shipment was entered; "manual" is one by one, in the web app or here.
_SOURCE = (
    "CASE WHEN s.is_created_via_api = 1 THEN 'api' "
    "WHEN s.BATCH_ID > 0 THEN 'file_upload' ELSE 'manual' END"
)
# {at} is the date the period applies to, {trip} the trip that counts.
_GROUPS = {
    "status": ("s.STATUS", "st.en_US"),
    "shipper": ("s.SHIPPER_ID", "sh.NAME"),
    "region": ("s.STATE_ID", "re.NAME"),
    "zone": ("s.ZONE_ID", "z.NAME"),
    "shipment_type": ("s.SHIPMENT_TYPE", "s.SHIPMENT_TYPE"),
    "driver": (
        "t.DRIVER_ID",
        "CONCAT(u.FIRST_NAME1, ' (', COALESCE(dc.SHORT_NAME, '-'), ') #', t.DRIVER_ID)",
    ),
    "failure_reason": ("f.code", "COALESCE(fc.DESCRIPTION, f.code)"),
    "attempts": ("s.DELIVERY_ATTEMPTS", "s.DELIVERY_ATTEMPTS"),
    "source": (_SOURCE, _SOURCE),
    "day": ("DATE({at})", "DATE({at})"),
    "weekday": ("WEEKDAY({at})", "DAYNAME({at})"),
    "month": ("LEFT(DATE({at}), 7)", "LEFT(DATE({at}), 7)"),
}
_JOINS = {
    "status": "LEFT JOIN shipment_attempt_status st ON st.ID = s.STATUS",
    "shipper": "LEFT JOIN shipper sh ON sh.ID = s.SHIPPER_ID",
    "region": "LEFT JOIN states re ON re.ID = s.STATE_ID",
    "zone": "LEFT JOIN zones z ON z.ID = s.ZONE_ID",
    "driver": (
        "LEFT JOIN trips t ON t.ID = {trip} "
        "LEFT JOIN users u ON u.USER_ID = t.DRIVER_ID "
        "LEFT JOIN driver_details dd ON dd.DRIVER_ID = t.DRIVER_ID "
        "LEFT JOIN company dc ON dc.ID = dd.COMPANY_ID"
    ),
    "failure_reason": (
        "LEFT JOIN delivery_failure_codes fc "
        "ON fc.REASON_CODE = f.code AND fc.LOCALE = 'en_US'"
    ),
}
# Failed attempts, plus failed shipments that have no failed-attempt record.
_FAILURES = """(
    SELECT a.SHIPMENT_ID AS shipment, NULLIF(a.FAILED_CODE, '') AS code,
           a.TRIP_ID AS trip, COALESCE(a.DELIVERY_DATE, DATE(a.UPDATED_DT)) AS day
    FROM shipment_delivery_attempt a WHERE a.STATUS = %(failed)s
    UNION ALL
    SELECT x.SHIPMENT_ID, NULLIF(x.FAILED_CODE, ''), x.TRIP_ID,
           COALESCE(x.DELIVERY_DATE, DATE(x.UPDATED_DT))
    FROM shipments x
    WHERE x.SHIPPER_ID IN %(shippers)s AND x.STATUS = %(failed)s AND NOT EXISTS (
        SELECT 1 FROM shipment_delivery_attempt y
        WHERE y.SHIPMENT_ID = x.SHIPMENT_ID AND y.STATUS = %(failed)s)
) f JOIN shipments s ON s.SHIPMENT_ID = f.shipment"""


class ShipmentFilters(DateRangeInput):
    date_field: Literal["created", "delivery"] = Field(
        default="created",
        description="Date the period applies to. Use delivery for questions about "
        "deliveries made or due.",
    )
    status: list[Status] | None = Field(default=None, max_length=19)
    shipper: str | None = Field(default=None, max_length=100, description="Shipper name.")
    region: str | None = Field(default=None, max_length=100)
    zone: str | None = Field(default=None, max_length=100, description="Comuna.")
    driver: str | None = Field(
        default=None, max_length=100, description="Driver's first name or number."
    )
    shipment_type: Literal[
        "Delivery", "Standard", "Express", "Transfer", "Spot", "Reverse"
    ] | None = None
    overdue: bool = Field(
        default=False, description="Only late ones: delivery date passed, not finished."
    )
    source: Source | None = Field(default=None, description="How it was created.")
    min_attempts: int | None = Field(default=None, ge=1, le=20)
    over_kg: float | None = Field(default=None, ge=0, le=10000)
    delivered_over_m: int | None = Field(
        default=None, ge=1, le=1_000_000,
        description="Delivered more than this many metres from the address; "
        "500 for 'far away'.",
    )
    without_photo: bool = Field(default=False, description="Delivered, no photo.")
    undelivered_packages: bool = Field(
        default=False, description="A scanned package is not marked delivered."
    )


class AnalysisInput(ShipmentFilters):
    measure: Measure = "shipments"
    group_by: list[Group] = Field(default_factory=list, max_length=2)
    compare_previous: bool = Field(
        default=False, description="Also give the value for the period before."
    )
    order: Literal["highest", "lowest"] | None = None
    limit: int = Field(default=20, ge=1, le=MAX_GROUPS)

    @model_validator(mode="after")
    def validate_choices(self) -> "AnalysisInput":
        if len(set(self.group_by)) != len(self.group_by):
            raise ValueError("group_by must not repeat a value")
        if "failure_reason" in self.group_by and self.measure != "failed_deliveries":
            raise ValueError("failure_reason needs the measure failed_deliveries")
        if self.compare_previous and _TIME_GROUPS & set(self.group_by):
            raise ValueError("compare_previous cannot be used with day or month")
        return self


class FindInput(ShipmentFilters):
    limit: int = Field(default=20, ge=1, le=MAX_LISTED)


def previous_range(period: str | None, start: date, last: date) -> tuple[date, date]:
    """The period to compare with: the same days one month or year before, or
    the days just before, as many as the period has."""
    if period in {"this_month", "last_month"}:
        end_of_previous = start - timedelta(1)
        first = end_of_previous.replace(day=1)
        if period == "last_month":
            return first, end_of_previous
        return first, min(first + (last - start), end_of_previous)
    if period == "this_year":
        day = 28 if (last.month, last.day) == (2, 29) else last.day
        return start.replace(year=start.year - 1), last.replace(year=last.year - 1, day=day)
    days = 7 if period == "this_week" else (last - start).days + 1
    return start - timedelta(days), last - timedelta(days)


def _normal(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(c if c.isalnum() else " " for c in decomposed
                    if not unicodedata.combining(c))
    return " ".join(plain.split())


def match_name(wanted: str, rows: list[dict[str, Any]], what: str) -> tuple[int, ...]:
    """Ids of the rows named `wanted`; asks again when that is not clear."""
    target = _normal(wanted)
    names = [(row["id"], row["name"], _normal(row["name"] or "")) for row in rows]
    names = [entry for entry in names if entry[2]]
    exact = tuple(i for i, _, name in names if name == target)
    if exact:
        return exact
    near = [
        (i, label) for i, label, name in names
        if target and (f" {target} " in f" {name} " or f" {name} " in f" {target} ")
    ]
    if len(near) == 1:
        return (near[0][0],)
    if near:
        options = [label for _, label in near[:8]]
        raise _ReportError(f"Several {what}s match '{wanted}': {', '.join(options)}.")
    close = difflib.get_close_matches(target, [name for _, _, name in names], 3, 0.7)
    labels = [next(label for _, label, name in names if name == c) for c in close]
    hint = f" Similar: {', '.join(labels)}." if labels else ""
    raise _ReportError(f"No {what} matches '{wanted}'.{hint}")


class AnalysisTools:
    def __init__(self, reports: ReportTools, database: ShipmentDatabase) -> None:
        self._reports = reports
        self._database = database

    async def zone_named(self, wanted: str) -> str | None:
        """The comuna with exactly this name, ignoring case and accents."""
        rows = await self._database.select("SELECT ID AS id, NAME AS name FROM zones", {})
        target = _normal(wanted)
        return next((r["name"] for r in rows if _normal(r["name"] or "") == target), None)

    async def _where(
        self, filters: ShipmentFilters, shippers: tuple[int, ...]
    ) -> tuple[list[str], dict[str, Any], set[str]]:
        """Conditions, their parameters and the joins they need."""
        conditions = ["s.SHIPPER_ID IN %(shippers)s"]
        params: dict[str, Any] = {"shippers": shippers, "failed": FAILED_STATUS_ID}
        joins: set[str] = set()

        async def by_name(what: str, wanted: str, sql: str, column: str) -> None:
            rows = await self._database.select(sql, {"shippers": shippers})
            params[what] = match_name(wanted, rows, what)
            conditions.append(f"{column} IN %({what})s")

        lookups = []
        if filters.shipper:
            lookups.append(by_name(
                "shipper", filters.shipper,
                "SELECT ID AS id, NAME AS name FROM shipper WHERE ID IN %(shippers)s",
                "s.SHIPPER_ID"))
        if filters.region:
            lookups.append(by_name(
                "region", filters.region,
                "SELECT ID AS id, NAME AS name FROM states", "s.STATE_ID"))
        if filters.zone:
            lookups.append(by_name(
                "zone", filters.zone,
                "SELECT ID AS id, NAME AS name FROM zones", "s.ZONE_ID"))
        await asyncio.gather(*lookups)

        if filters.driver:
            joins.add("driver")
            name = filters.driver.strip().lstrip("#")
            if name.isdecimal():
                conditions.append("t.DRIVER_ID = %(driver)s")
                params["driver"] = int(name)
            else:
                conditions.append("u.FIRST_NAME1 = %(driver)s")
                params["driver"] = name
        if filters.status:
            conditions.append("s.STATUS IN %(statuses)s")
            params["statuses"] = tuple(_STATUS_IDS[s] for s in filters.status)
        if filters.shipment_type:
            conditions.append("s.SHIPMENT_TYPE = %(shipment_type)s")
            params["shipment_type"] = filters.shipment_type
        if filters.overdue:
            conditions.append("s.DELIVERY_DATE < %(today)s AND s.STATUS NOT IN %(finished)s")
            params["today"] = report_tools._today()
            params["finished"] = _FINISHED
        if filters.source:
            conditions.append(f"{_SOURCE} = %(source)s")
            params["source"] = filters.source
        if filters.min_attempts:
            conditions.append("s.DELIVERY_ATTEMPTS >= %(min_attempts)s")
            params["min_attempts"] = filters.min_attempts
        if filters.over_kg is not None:
            conditions.append("s.WEIGHT > %(over_kg)s")
            params["over_kg"] = filters.over_kg
        if filters.delivered_over_m:
            conditions.append(
                "s.STATUS = 5 AND EXISTS (SELECT 1 FROM shipment_delivery_attempt a "
                f"WHERE a.SHIPMENT_ID = s.SHIPMENT_ID AND a.STATUS = 5 AND {HAS_POSITION} "
                f"AND {DISTANCE_M} > %(delivered_over_m)s)")
            params["delivered_over_m"] = filters.delivered_over_m
        if filters.without_photo:
            conditions.append(
                "s.STATUS = 5 AND NOT EXISTS (SELECT 1 FROM delivery_images i "
                "WHERE i.SHIPMENT_ID = s.SHIPMENT_ID)")
        if filters.undelivered_packages:
            conditions.append(
                "EXISTS (SELECT 1 FROM packages p WHERE p.shipment_id = s.SHIPMENT_ID "
                "AND p.TRIP_ID = s.TRIP_ID AND p.delivered + 0 = 0)")
        return conditions, params, joins

    async def analyze(
        self, request: AnalysisInput, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        start, last = self._reports._range(request, MAX_RANGE_DAYS)
        shippers = await self._reports._shippers(context)
        conditions, params, joins = await self._where(request, shippers)

        failures = request.measure == "failed_deliveries"
        at = "f.day" if failures else report_tools._DATE_COLUMNS[request.date_field]
        source = _FAILURES if failures else "shipments s"
        if request.measure == "delivery_hours":
            source += (
                " JOIN shipment_delivery_attempt done ON done.SHIPMENT_ID = s.SHIPMENT_ID"
                " AND done.STATUS = 5 AND s.STATUS = 5 AND done.UPDATED_DT >= s.CREATED_DT"
            )
        if request.measure == "first_attempt_percent":
            conditions.append("s.STATUS = 5")
        conditions += [f"{at} >= %(start)s", f"{at} < %(end)s"]
        value = _VALUES[request.measure]

        def build(groups: list[Group]) -> str:
            used = joins | {g for g in groups if g in _JOINS}
            tables = " ".join(_JOINS[name] for name in _JOINS if name in used)
            tables = tables.format(trip="f.trip" if failures else "s.TRIP_ID")
            # Grouped by id, so two zones or drivers with one name stay apart.
            keys = [_GROUPS[g][0].format(at=at) for g in groups]
            labels = [f"MAX({_GROUPS[g][1].format(at=at)}) AS {g}" for g in groups]
            ids = [f"{key} AS key{i}" for i, key in enumerate(keys)]
            columns = [*ids, *labels, f"{value} AS value", "COUNT(*) AS shipments"]
            sql = (
                f"SELECT {', '.join(columns)} FROM {source} {tables} "
                f"WHERE {' AND '.join(conditions)}"
            )
            if not groups:
                return sql
            by_time = request.order is None and groups[0] in _TIME_GROUPS
            direction = "ASC" if request.order == "lowest" else "DESC"
            ordering = "key0, value DESC" if by_time else f"value {direction}, key0"
            return (
                f"{sql} GROUP BY {', '.join(f'key{i}' for i in range(len(groups)))} "
                f"ORDER BY {ordering} LIMIT %(limit)s"
            )

        def run(groups: list[Group], first: date, end: date, limit: int) -> Any:
            return self._database.select(build(groups), {
                **params, "start": first, "end": end + timedelta(1), "limit": limit,
            })

        queries = [run([], start, last, 1)]
        if request.group_by:
            queries.append(run(request.group_by, start, last, request.limit + 1))
        before = previous_range(request.period, start, last)
        if request.compare_previous:
            queries.append(run([], *before, 1))
            if request.group_by:
                queries.append(run(request.group_by, *before, 1000))
        results = await asyncio.gather(*queries)

        counted = request.measure in {"shipments", "packages", "failed_deliveries"}
        empty = 0 if counted else None

        def number(row: dict[str, Any]) -> Any:
            found = row["value"]
            if found is None:
                return empty
            return int(found) if counted else float(found)

        data: dict[str, Any] = {
            "measure": request.measure,
            "dateField": "delivery" if failures else request.date_field,
            "from": start.isoformat(),
            "to": last.isoformat(),
            "total": number(results[0][0]),
        }
        notes = [_NOTES.get(request.measure), OVERDUE_NOTE if request.overdue else None]
        if any(notes):
            data["meaning"] = " ".join(note for note in notes if note)
        if not counted:
            data["basedOnShipments"] = results[0][0]["shipments"]
        if request.compare_previous:
            data["previous"] = {
                "from": before[0].isoformat(), "to": before[1].isoformat(),
                "total": number(results[2 if request.group_by else 1][0]),
            }
        if request.group_by:
            keys = [f"key{i}" for i in range(len(request.group_by))]
            earlier = {
                tuple(row[k] for k in keys): number(row)
                for row in (results[3] if request.compare_previous else [])
            }
            rows = []
            for row in results[1][: request.limit]:
                entry = _plain({g: row[g] or "Not recorded" for g in request.group_by})
                entry["value"] = number(row)
                if not counted:
                    entry["shipments"] = row["shipments"]
                if request.compare_previous:
                    entry["previous"] = earlier.get(tuple(row[k] for k in keys), empty)
                rows.append(entry)
            data["rows"] = rows
            data["moreRowsExist"] = len(results[1]) > request.limit
        return data

    async def find(
        self, request: FindInput, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        start, last = self._reports._range(request, MAX_RANGE_DAYS)
        shippers = await self._reports._shippers(context)
        conditions, params, joins = await self._where(request, shippers)
        at = report_tools._DATE_COLUMNS[request.date_field]
        conditions += [f"{at} >= %(start)s", f"{at} < %(end)s"]
        extra = _JOINS["driver"].format(trip="s.TRIP_ID") if "driver" in joins else ""
        where = " AND ".join(conditions)
        params |= {"start": start, "end": last + timedelta(1), "limit": request.limit}
        counted, rows = await asyncio.gather(
            self._database.select(
                f"SELECT COUNT(*) AS total FROM shipments s {extra} WHERE {where}", params),
            self._database.select(
                "SELECT s.SHIPMENT_ID AS shipmentId, st.en_US AS statusEn, "
                "s.CUSTOMER_ORDER AS customerOrder, s.DELIVERY_DATE AS deliveryDateString, "
                "CONCAT(z.NAME, ', ', re.NAME) AS addressStateZone "
                f"FROM shipments s {_JOINS['status']} {_JOINS['zone']} {_JOINS['region']} "
                f"{extra} WHERE {where} ORDER BY s.SHIPMENT_ID DESC LIMIT %(limit)s",
                params),
        )
        shipments = [_plain(row) for row in rows]
        total = counted[0]["total"]
        if shipments:
            context.display.add(context.thread_id, context.turn_id, shipments_block(
                {"shipments": shipments, "totalCount": total}))
        data = {
            "dateField": request.date_field,
            "from": start.isoformat(),
            "to": last.isoformat(),
            "totalCount": total,
            "shownToUser": len(shipments),
            "firstShipments": shipments[:LISTED_TO_MODEL],
        }
        if request.overdue:
            data["meaning"] = OVERDUE_NOTE
        return data


def create_analysis_tools(
    reports: ReportTools, database: ShipmentDatabase
) -> list[BaseTool]:
    analysis = AnalysisTools(reports, database)

    @tool(args_schema=AnalysisInput)
    async def analyze_shipments(
        runtime: ToolRuntime[AgentRuntimeContext], **choices: Any
    ) -> dict[str, Any]:
        """Totals, rankings, averages and comparisons of shipments."""
        return await _answer(analysis.analyze(AnalysisInput(**choices), runtime.context))

    @tool(args_schema=FindInput)
    async def find_shipments(
        runtime: ToolRuntime[AgentRuntimeContext], **choices: Any
    ) -> dict[str, Any]:
        """List the shipments that match filters, newest first."""
        return await _answer(analysis.find(FindInput(**choices), runtime.context))

    return [analyze_shipments, find_shipments]
