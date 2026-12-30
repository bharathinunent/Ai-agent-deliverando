"""Four fixed, read-only shipment reports read from the database.

The database holds every company's shipments, so each query is limited to the
shippers Deliverando returns for the user's own token. That list is fetched for
every report; if it cannot be read, or is empty, no query runs.
"""

import asyncio
import time
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Literal

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolRuntime
from pydantic import BaseModel, Field, model_validator

from app.agent.context import AgentRuntimeContext
from app.services.deliverando_api import (
    DeliverandoAPIError,
    DeliverandoAPIService,
    EndpointName,
)
from app.services.shipment_database import DatabaseError, ShipmentDatabase
from app.tools.shipment_tools import ShipmentIdInput, _shown

FAILED_STATUS_ID = 7
MAX_RANGE_DAYS = 366
MAX_DAILY_RANGE_DAYS = 31
MAX_ROWS = 50
# How long a user's shipper list is reused, so a change in access (or a revoked
# token) takes at most this long to reach the reports.
SHIPPERS_TTL_SECONDS = 120

Period = Literal[
    "today", "yesterday", "last_7_days", "last_30_days",
    "this_week", "this_month", "last_month", "this_year", "tomorrow", "next_7_days",
]

# {column} is filled from _DATE_COLUMNS only, never from user input.
_DATE_COLUMNS = {"created": "s.CREATED_DT", "delivery": "s.DELIVERY_DATE"}

_STATUS_COUNTS_SQL = """
SELECT {day} AS day, st.en_US AS status, st.es_CL AS statusEs, COUNT(*) AS total
FROM shipments s
LEFT JOIN shipment_attempt_status st ON st.ID = s.STATUS
WHERE s.SHIPPER_ID IN %(shippers)s
  AND {column} >= %(start)s AND {column} < %(end)s
GROUP BY day, s.STATUS, st.en_US, st.es_CL
ORDER BY day, total DESC
"""

# Many failed shipments have no failed-attempt record, so those are added from
# the shipment itself (second half) and never counted twice.
_FAILURES_SQL = """
SELECT f.code AS code, en.DESCRIPTION AS reason, es.DESCRIPTION AS reasonEs,
       COUNT(*) AS failures, COUNT(DISTINCT f.shipment) AS shipments
FROM (
    SELECT a.SHIPMENT_ID AS shipment, NULLIF(a.FAILED_CODE, '') AS code
    FROM shipment_delivery_attempt a
    JOIN shipments s ON s.SHIPMENT_ID = a.SHIPMENT_ID
    WHERE s.SHIPPER_ID IN %(shippers)s AND a.STATUS = %(failed)s
      AND COALESCE(a.DELIVERY_DATE, DATE(a.UPDATED_DT)) >= %(start)s
      AND COALESCE(a.DELIVERY_DATE, DATE(a.UPDATED_DT)) < %(end)s
    UNION ALL
    SELECT s.SHIPMENT_ID, NULLIF(s.FAILED_CODE, '')
    FROM shipments s
    WHERE s.SHIPPER_ID IN %(shippers)s AND s.STATUS = %(failed)s
      AND COALESCE(s.DELIVERY_DATE, DATE(s.UPDATED_DT)) >= %(start)s
      AND COALESCE(s.DELIVERY_DATE, DATE(s.UPDATED_DT)) < %(end)s
      AND NOT EXISTS (
          SELECT 1 FROM shipment_delivery_attempt x
          WHERE x.SHIPMENT_ID = s.SHIPMENT_ID AND x.STATUS = %(failed)s)
) f
LEFT JOIN delivery_failure_codes en ON en.REASON_CODE = f.code AND en.LOCALE = 'en_US'
LEFT JOIN delivery_failure_codes es ON es.REASON_CODE = f.code AND es.LOCALE = 'es_CL'
GROUP BY f.code, en.DESCRIPTION, es.DESCRIPTION
ORDER BY failures DESC
"""

_SHIPMENT_SQL = """
SELECT s.SHIPMENT_ID AS shipmentId, st.en_US AS status, st.es_CL AS statusEs
FROM shipments s
LEFT JOIN shipment_attempt_status st ON st.ID = s.STATUS
WHERE s.SHIPMENT_ID = %(shipment)s AND s.SHIPPER_ID IN %(shippers)s
"""

_ATTEMPTS_SQL = """
SELECT a.DELIVERY_ATTEMPT_NUMBER AS attempt, a.DELIVERY_DATE AS deliveryDate,
       st.en_US AS status, st.es_CL AS statusEs,
       COALESCE(fc.DESCRIPTION, NULLIF(a.FAILED_CODE, '')) AS failedReason,
       a.FAILED_DESCRIPTION AS failedNote, a.STATUS_CHANGE_REASON AS changeReason,
       a.TRIP_ID AS tripId, a.UPDATED_DT AS updated
FROM shipment_delivery_attempt a
JOIN shipments s ON s.SHIPMENT_ID = a.SHIPMENT_ID
LEFT JOIN shipment_attempt_status st ON st.ID = a.STATUS
LEFT JOIN delivery_failure_codes fc
       ON fc.REASON_CODE = a.FAILED_CODE AND fc.LOCALE = 'en_US'
WHERE a.SHIPMENT_ID = %(shipment)s AND s.SHIPPER_ID IN %(shippers)s
ORDER BY a.DELIVERY_ATTEMPT_NUMBER, a.ID
LIMIT %(limit)s
"""

# A trip can carry other companies' shipments: only this shipment's stop and
# facts about the trip itself are read, never its addresses or costs.
_TRIPS_SQL = """
SELECT t.ID AS tripId, ts.status AS tripStatus, t.TRIP_TYPE AS tripType,
       t.PICK_UP_DATE AS pickupDate, t.START_TIME AS startTime, t.END_TIME AS endTime,
       t.VEHICLE_TYPE AS vehicleType, d.SEQ_ORDER AS stopNumber,
       d.ARRIVES_AT AS plannedArrival, u.FIRST_NAME1 AS driver,
       c.SHORT_NAME AS driverCompany, (s.TRIP_ID <=> t.ID) AS isCurrentTrip
FROM trip_details d
JOIN shipments s ON s.SHIPMENT_ID = d.SHIPMENT_ID
JOIN trips t ON t.ID = d.TRIP_ID
LEFT JOIN trips_status ts ON ts.id = t.STATUS
LEFT JOIN driver_details dd ON dd.DRIVER_ID = t.DRIVER_ID
LEFT JOIN users u ON u.USER_ID = dd.DRIVER_ID
LEFT JOIN company c ON c.ID = dd.COMPANY_ID
WHERE d.SHIPMENT_ID = %(shipment)s AND s.SHIPPER_ID IN %(shippers)s
ORDER BY isCurrentTrip DESC, t.ID DESC
LIMIT %(limit)s
"""


class DateRangeInput(BaseModel):
    period: Period | None = Field(
        default=None,
        description="Named period. Use it for relative dates instead of working "
        "them out. Defaults to last_30_days when no dates are given.",
    )
    date_from: date | None = Field(
        default=None, description="First day, when the user names exact dates."
    )
    date_to: date | None = Field(default=None, description="Last day, included.")

    @model_validator(mode="after")
    def validate_range(self) -> "DateRangeInput":
        if self.period and (self.date_from or self.date_to):
            raise ValueError("give either period or dates, not both")
        if self.date_to and not self.date_from:
            raise ValueError("date_from is required with date_to")
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must be on or before date_to")
        return self

    def days(self, today: date) -> tuple[date, date]:
        """First and last day, both included."""
        if self.date_from:
            return self.date_from, self.date_to or max(today, self.date_from)
        month = today.replace(day=1)
        ranges = {
            "today": (today, today),
            "yesterday": (today - timedelta(1), today - timedelta(1)),
            "tomorrow": (today + timedelta(1), today + timedelta(1)),
            "next_7_days": (today + timedelta(1), today + timedelta(7)),
            "last_7_days": (today - timedelta(6), today),
            "last_30_days": (today - timedelta(29), today),
            "this_week": (today - timedelta(today.weekday()), today),
            "this_month": (month, today),
            "last_month": (
                (month - timedelta(1)).replace(day=1), month - timedelta(1)
            ),
            "this_year": (today.replace(month=1, day=1), today),
        }
        return ranges[self.period or "last_30_days"]


class StatusCountsInput(DateRangeInput):
    date_field: Literal["created", "delivery"] = Field(
        default="created",
        description="Which date the period applies to: created, or delivery date.",
    )
    by_day: bool = Field(
        default=False, description="Also split per day (at most 31 days)."
    )


class _ReportError(Exception):
    """Carries a message that is safe to show."""


def _today() -> date:
    return datetime.now(timezone.utc).date()  # the database's clock is UTC


def _plain(row: dict[str, Any]) -> dict[str, Any]:
    """A JSON-friendly row without its empty values."""
    out: dict[str, Any] = {}
    for key, value in row.items():
        if value is None or value == "":
            continue
        if isinstance(value, datetime):
            value = value.strftime("%Y-%m-%d %H:%M UTC")
        elif isinstance(value, date):
            value = value.isoformat()
        elif isinstance(value, timedelta):  # how the driver returns TIME
            minutes = int(value.total_seconds()) // 60
            value = f"{minutes // 60:02d}:{minutes % 60:02d}"
        elif isinstance(value, Decimal):
            value = float(value)
        out[key] = value
    return out


class ReportTools:
    def __init__(self, api: DeliverandoAPIService, database: ShipmentDatabase) -> None:
        self._api = api
        self._database = database
        self._shipper_cache: dict[str, tuple[float, tuple[int, ...]]] = {}

    async def _shippers(self, context: AgentRuntimeContext) -> tuple[int, ...]:
        now = time.monotonic()
        cached = self._shipper_cache.get(context.user_scope)
        if cached is not None and now - cached[0] < SHIPPERS_TTL_SECONDS:
            return cached[1]
        result = await self._api.get(EndpointName.SHIPPERS, context.access_token)
        items = result.data if isinstance(result.data, list) else []
        ids = {
            int(item["id"])
            for item in items
            if isinstance(item, dict) and str(item.get("id", "")).isdecimal()
        }
        if not ids:
            raise _ReportError("No shippers are available for this user.")
        shippers = tuple(sorted(ids))
        self._shipper_cache = {
            key: entry
            for key, entry in self._shipper_cache.items()
            if now - entry[0] < SHIPPERS_TTL_SECONDS
        }
        self._shipper_cache[context.user_scope] = (now, shippers)
        return shippers

    @staticmethod
    def _range(filters: DateRangeInput, max_days: int) -> tuple[date, date]:
        start, last = filters.days(_today())
        if (last - start).days + 1 > max_days:
            raise _ReportError(f"The period can be at most {max_days} days.")
        return start, last

    async def status_counts(
        self, filters: StatusCountsInput, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        start, last = self._range(
            filters, MAX_DAILY_RANGE_DAYS if filters.by_day else MAX_RANGE_DAYS
        )
        column = _DATE_COLUMNS[filters.date_field]
        rows = await self._database.select(
            _STATUS_COUNTS_SQL.format(
                column=column, day=f"DATE({column})" if filters.by_day else "NULL"
            ),
            {
                "shippers": await self._shippers(context),
                "start": start,
                "end": last + timedelta(1),
            },
        )
        totals: dict[str, dict[str, Any]] = {}
        days: dict[str, dict[str, int]] = {}
        for row in rows:
            name = row["status"] or "Unknown"
            entry = totals.setdefault(
                name, _plain({"status": name, "statusEs": row["statusEs"], "count": 0})
            )
            entry["count"] += row["total"]
            if filters.by_day:
                days.setdefault(row["day"].isoformat(), {})[name] = row["total"]
        data: dict[str, Any] = {
            "dateField": filters.date_field,
            "from": start.isoformat(),
            "to": last.isoformat(),
            "total": sum(entry["count"] for entry in totals.values()),
            "statuses": sorted(totals.values(), key=lambda e: -e["count"]),
        }
        if filters.by_day:
            data["days"] = [
                {"date": day, "total": sum(counts.values()), "statuses": counts}
                for day, counts in days.items()
            ]
        return data

    async def failure_reasons(
        self, filters: DateRangeInput, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        start, last = self._range(filters, MAX_RANGE_DAYS)
        rows = await self._database.select(
            _FAILURES_SQL,
            {
                "shippers": await self._shippers(context),
                "failed": FAILED_STATUS_ID,
                "start": start,
                "end": last + timedelta(1),
            },
        )
        return {
            "from": start.isoformat(),
            "to": last.isoformat(),
            "totalFailures": sum(row["failures"] for row in rows),
            "reasons": [
                _plain({
                    **row,
                    "reason": row["reason"] or row["code"] or "No reason recorded",
                })
                for row in rows[:MAX_ROWS]
            ],
        }

    async def _for_shipment(
        self, sql: str, key: str, shipment_id: str, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        params = {
            "shipment": int(shipment_id),
            "shippers": await self._shippers(context),
            "limit": MAX_ROWS,
        }
        found, rows = await asyncio.gather(
            self._database.select(_SHIPMENT_SQL, params),
            self._database.select(sql, params),
        )
        if not found:
            # The same answer whether it is missing or another company's.
            raise _ReportError(f"Shipment {shipment_id} was not found.")
        return {**_plain(found[0]), key: [_plain(row) for row in rows]}

    async def delivery_attempts(
        self, shipment_id: str, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        return await self._for_shipment(_ATTEMPTS_SQL, "attempts", shipment_id, context)

    async def trip_info(
        self, shipment_id: str, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        data = await self._for_shipment(_TRIPS_SQL, "trips", shipment_id, context)
        for trip in data["trips"]:
            trip["isCurrentTrip"] = bool(trip["isCurrentTrip"])
        return data


async def _answer(report: Any) -> dict[str, Any]:
    try:
        return {"ok": True, "data": await report}
    except (_ReportError, DatabaseError, DeliverandoAPIError) as exc:
        return {"ok": False, "error": str(exc)}


def create_report_tools(reports: ReportTools) -> list[BaseTool]:

    @tool(args_schema=StatusCountsInput)
    async def get_shipment_status_counts(
        runtime: ToolRuntime[AgentRuntimeContext],
        period: Period | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        date_field: Literal["created", "delivery"] = "created",
        by_day: bool = False,
    ) -> dict[str, Any]:
        """Count shipments by current status over a period, optionally per day."""
        filters = StatusCountsInput(
            period=period, date_from=date_from, date_to=date_to,
            date_field=date_field, by_day=by_day,
        )
        return await _answer(reports.status_counts(filters, runtime.context))

    @tool(args_schema=DateRangeInput)
    async def get_failed_delivery_reasons(
        runtime: ToolRuntime[AgentRuntimeContext],
        period: Period | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
    ) -> dict[str, Any]:
        """Count failed deliveries by reason over a period of delivery dates."""
        filters = DateRangeInput(period=period, date_from=date_from, date_to=date_to)
        return await _answer(reports.failure_reasons(filters, runtime.context))

    @tool(args_schema=ShipmentIdInput)
    async def get_delivery_attempts(
        shipment_id: str, runtime: ToolRuntime[AgentRuntimeContext]
    ) -> dict[str, Any]:
        """Get each delivery attempt of one shipment: date, outcome and reason."""
        return _shown(
            "get_delivery_attempts",
            await _answer(reports.delivery_attempts(shipment_id, runtime.context)),
            runtime.context,
        )

    @tool(args_schema=ShipmentIdInput)
    async def get_shipment_trip(
        shipment_id: str, runtime: ToolRuntime[AgentRuntimeContext]
    ) -> dict[str, Any]:
        """Get the trips of one shipment: status, driver, vehicle, times, stop."""
        return _shown(
            "get_shipment_trip",
            await _answer(reports.trip_info(shipment_id, runtime.context)),
            runtime.context,
        )

    return [
        get_shipment_status_counts,
        get_failed_delivery_reasons,
        get_delivery_attempts,
        get_shipment_trip,
    ]
