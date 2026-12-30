"""Records the Deliverando API does not return, read from the database.

Proof of delivery, package scans and edits of one shipment; trips; drivers;
failed notifications; and rows a file upload refused. As in `report_tools`, the
SQL is fixed and limited to the user's shippers. What the web app shows only on
a page that needs a privilege needs the same privilege here.

Never returned: ID numbers, contact details, licence numbers or images, bank
data, image links, and raw error texts of the mail server.
"""

from collections import Counter
from datetime import date, timedelta
import time
from typing import Any, Literal

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolRuntime
from pydantic import Field

from app.agent.context import AgentRuntimeContext
from app.agent.display import page_block
from app.services.shipment_database import ShipmentDatabase
from app.tools import report_tools
from app.tools.report_tools import (
    MAX_RANGE_DAYS,
    MAX_ROWS,
    SHIPPERS_TTL_SECONDS,
    DateRangeInput,
    ReportTools,
    _answer,
    _plain,
    _ReportError,
)
from app.tools.shipment_tools import ShipmentIdInput, _shown

# Metres between where the driver marked delivery attempt `a` and the address
# of shipment `s`. The stored DISTANCE_TO_DELIVERY is always 0 since 2022.
DISTANCE_M = (
    "ROUND(12742000 * ASIN(SQRT("
    "POW(SIN(RADIANS(a.LATITUDE - s.LATITUDE) / 2), 2) + "
    "COS(RADIANS(s.LATITUDE)) * COS(RADIANS(a.LATITUDE)) * "
    "POW(SIN(RADIANS(a.LONGITUDE - s.LONGITUDE) / 2), 2))))"
)
HAS_POSITION = "a.LATITUDE <> 0 AND s.LATITUDE <> 0"

_PROOF_SQL = f"""
SELECT a.DELIVERY_ATTEMPT_NUMBER AS attempt, a.UPDATED_DT AS deliveredAt,
       NULLIF(TRIM(a.DELIVERED_PERSON), '') AS receivedBy,
       CASE WHEN {HAS_POSITION} THEN {DISTANCE_M} END AS metresFromAddress,
       (SELECT COUNT(*) FROM delivery_images i WHERE i.SHIPMENT_ID = a.SHIPMENT_ID
          AND i.SHIPMENT_DELIVERY_ATTEMPT_ID = a.ID
          AND COALESCE(i.IS_SIGNATURE, 0) = 0) AS photos,
       (SELECT COUNT(*) FROM delivery_images i WHERE i.SHIPMENT_ID = a.SHIPMENT_ID
          AND i.SHIPMENT_DELIVERY_ATTEMPT_ID = a.ID AND i.IS_SIGNATURE = 1) AS signatures
FROM shipment_delivery_attempt a
JOIN shipments s ON s.SHIPMENT_ID = a.SHIPMENT_ID
WHERE a.SHIPMENT_ID = %(shipment)s AND s.SHIPPER_ID IN %(shippers)s AND a.STATUS = 5
ORDER BY a.ID
LIMIT %(limit)s
"""

_PACKAGES_SQL = """
SELECT NULLIF(p.data, '') AS barcode, p.scan_type AS scanType, p.TRIP_ID AS tripId,
       p.delivered + 0 AS delivered, p.CREATED_DT AS scannedAt,
       s.NUMBER_OF_PACKAGES AS declared
FROM packages p
JOIN shipments s ON s.SHIPMENT_ID = p.shipment_id
WHERE p.shipment_id = %(shipment)s AND s.SHIPPER_ID IN %(shippers)s
ORDER BY p.id DESC
LIMIT %(limit)s
"""

# Status and trip changes are left out: other tools have them.
_CHANGES_SQL = """
SELECT r.UPDATED_DT AS changedAt, r.UPDATED_BY AS changedBy,
       r.DELIVERY_DATE AS deliveryDate, r.NEXT_DELIVERY_DATE AS nextDeliveryDate,
       r.DELIVERY_START_TIME AS windowStart, r.DELIVERY_END_TIME AS windowEnd,
       r.ADDRESS AS address, r.ADDRESS_ADDITIONAL_LINE AS addressLine2,
       z.NAME AS zone, re.NAME AS region,
       r.RECP_NAME AS recipientName, r.RECP_LAST_NAME AS recipientLastName,
       r.RECP_NOTIFICATION_PHONE AS recipientPhone,
       r.RECP_NOTIFICATION_EMAIL AS recipientEmail,
       r.NUMBER_OF_PACKAGES AS packages, r.WEIGHT AS weightKg,
       r.CUSTOMER_ORDER AS customerOrder,
       r.SPECIAL_DELIVERY_INSTRUCTIONS AS instructions
FROM shipments_rev r
JOIN shipments s ON s.SHIPMENT_ID = r.SHIPMENT_ID
LEFT JOIN zones z ON z.ID = r.ZONE_ID
LEFT JOIN states re ON re.ID = r.STATE_ID
WHERE r.SHIPMENT_ID = %(shipment)s AND s.SHIPPER_ID IN %(shippers)s
ORDER BY r.REV_ID DESC
LIMIT %(limit)s
"""

_USER_SQL = """
SELECT u.USER_ID AS userId, pp.ACCESS_KEY AS privilege
FROM token k
JOIN users u ON u.USER_ID = k.user_id
LEFT JOIN role_page_privileges_2 rp ON rp.ROLE_ID = u.ROLE_2_ID
LEFT JOIN page_privilege pp ON pp.ID = rp.PRIVILEGE_ID
WHERE k.token = %(token)s AND BINARY k.token = %(token)s
  AND k.token_type = 'BEARER' AND k.expired = 0 AND k.revoked = 0
"""

# One row per trip with a shipment of the user. `others` are shipments of other
# companies on it: such a trip's cost and distance are not only the user's.
_USER_TRIPS = """(
    SELECT d.TRIP_ID AS trip,
           COUNT(DISTINCT IF(s.SHIPPER_ID IN %(shippers)s, s.SHIPMENT_ID, NULL)) AS stops,
           SUM(NOT COALESCE(s.SHIPPER_ID IN %(shippers)s, 0)) AS others
    FROM trips x
    JOIN trip_details d ON d.TRIP_ID = x.ID
    JOIN shipments s ON s.SHIPMENT_ID = d.SHIPMENT_ID
    WHERE x.PICK_UP_DATE >= %(start)s AND x.PICK_UP_DATE < %(end)s
    GROUP BY d.TRIP_ID
    HAVING stops > 0
) m JOIN trips t ON t.ID = m.trip"""

TripMeasure = Literal["trips", "stops", "distance_km", "cost"]
TripGroup = Literal["trip", "driver", "day", "month", "status", "vehicle_type"]
_TRIP_VALUES = {
    "trips": "COUNT(*)",
    "stops": "SUM(m.stops)",
    "distance_km": "ROUND(SUM(t.TOTAL_DISTANCE), 1)",
    "cost": "ROUND(SUM(t.TOTAL_COST))",
}
_TRIP_NOTES = {
    "trips": "Trips with the user's shipments, planned ones included.",
    "stops": "The user's shipments on the trips.",
    "distance_km": "Kilometres.",
    "cost": "Total cost in pesos, manual adjustments included.",
}
_DRIVER_NAME = "CONCAT(u.FIRST_NAME1, ' (', COALESCE(c.SHORT_NAME, '-'), ') #', t.DRIVER_ID)"
_TRIP_GROUPS = {
    "trip": ("t.ID", "t.ID"),
    "driver": ("t.DRIVER_ID", _DRIVER_NAME),
    "day": ("t.PICK_UP_DATE", "t.PICK_UP_DATE"),
    "month": ("LEFT(t.PICK_UP_DATE, 7)", "LEFT(t.PICK_UP_DATE, 7)"),
    "status": ("t.STATUS", "ts.status"),
    "vehicle_type": ("t.VEHICLE_TYPE", "t.VEHICLE_TYPE"),
}
_TRIP_JOINS = """
LEFT JOIN users u ON u.USER_ID = t.DRIVER_ID
LEFT JOIN driver_details dd ON dd.DRIVER_ID = t.DRIVER_ID
LEFT JOIN company c ON c.ID = dd.COMPANY_ID
LEFT JOIN trips_status ts ON ts.id = t.STATUS"""

_DRIVERS_SQL = f"""
SELECT {_DRIVER_NAME} AS driver, dd.SCORE AS score, COUNT(DISTINCT t.ID) AS trips,
       dd.LICENSE_EXPIRY_DT AS licenceExpires,
       MIN(v.INSPECTION_EXPIRE_DATE) AS inspectionExpires,
       MIN(v.REG_EXPIRE_DATE) AS registrationExpires
FROM {_USER_TRIPS}
JOIN driver_details dd ON dd.DRIVER_ID = t.DRIVER_ID
JOIN users u ON u.USER_ID = t.DRIVER_ID
LEFT JOIN company c ON c.ID = dd.COMPANY_ID
LEFT JOIN vehicle_driver vd ON vd.DRIVER_ID = t.DRIVER_ID
LEFT JOIN vehicle_details v ON v.VEHICLE_ID = vd.VEHICLE_ID
WHERE t.STATUS <> 7 {{driver}}
GROUP BY t.DRIVER_ID, u.FIRST_NAME1, c.SHORT_NAME, dd.SCORE, dd.LICENSE_EXPIRY_DT
"""

# STRAIGHT_JOIN: left to itself the database starts from every shipment of the
# user, which takes longer than a statement may.
_NOTIFICATIONS_SQL = """
SELECT STRAIGHT_JOIN s.SHIPMENT_ID AS shipmentId, n.failedAt, n.error
FROM (
    SELECT STRAIGHT_JOIN l.created_dt AS failedAt, LEFT(l.error_txt, 300) AS error,
           CAST(JSON_VALUE(e.notification_data, '$.smtpVO.values.shipmentId')
                AS UNSIGNED) AS shipment
    FROM notification_event_log l
    JOIN notification_event e ON e.id = l.notification_event_id
    WHERE l.status = 1 AND l.created_dt >= %(start)s AND l.created_dt < %(end)s
) n
JOIN shipments s ON s.SHIPMENT_ID = n.shipment
WHERE s.SHIPPER_ID IN %(shippers)s {shipment}
ORDER BY n.failedAt DESC
LIMIT 1000
"""

# A row whose shipper was not recognised has none; it is shown to the uploader.
_UPLOADS_SQL = """
SELECT b.BATCH_ID AS upload, h.FILENAME AS file, b.`ROW_NUMBER` AS rowNumber,
       b.CUSTOMER_ORDER AS customerOrder, b.CREATED_DT AS uploadedAt,
       LEFT(b.ERROR_MESSAGE, 300) AS error
FROM shipment_batch b
LEFT JOIN batch h ON h.BATCH_ID = b.BATCH_ID
WHERE b.IS_SHIPMENT_BATCH_VALID = 0
  AND b.CREATED_DT >= %(start)s AND b.CREATED_DT < %(end)s
  AND (b.SHIPPER_ID IN %(shippers)s OR (b.SHIPPER_ID IS NULL AND h.USER_ID = %(user)s))
ORDER BY b.BATCH_ID DESC, b.`ROW_NUMBER`
LIMIT 1000
"""

LISTED = 20

RecordTopic = Literal["proof_of_delivery", "packages", "changes"]
OperationTopic = Literal[
    "driver_scores", "expiring_documents", "failed_notifications", "upload_errors"
]
# Topic -> the web app privilege that shows the same data, and its page.
_PRIVILEGES = {
    "trips": ("view_tripsList", "Trips"),
    "driver_scores": ("view_driverList", "Driver"),
    "expiring_documents": ("view_driverList", "Driver"),
    "upload_errors": ("view_batch", "Shipment uploads"),
}

# Topic -> the web app page an answer links to.
_PAGES = {
    "driver_scores": "drivers", "expiring_documents": "drivers",
    "upload_errors": "uploads",
}


class ShipmentRecordsInput(ShipmentIdInput):
    topic: RecordTopic


class TripReportInput(DateRangeInput):
    measure: TripMeasure = "trips"
    group_by: TripGroup | None = None
    order: Literal["highest", "lowest"] = "highest"
    limit: int = Field(default=10, ge=1, le=MAX_ROWS)


class OperationsReportInput(DateRangeInput):
    topic: OperationTopic
    driver: str | None = Field(
        default=None, max_length=100, description="Driver's first name or number."
    )
    shipment_id: int | None = Field(
        default=None, ge=1, description="Only for failed_notifications."
    )
    within_days: int = Field(
        default=60, ge=0, le=366, description="Only for expiring_documents."
    )


class OperationsTools:
    def __init__(self, reports: ReportTools, database: ShipmentDatabase) -> None:
        self._reports = reports
        self._database = database
        self._users: dict[str, tuple[float, int, frozenset[str]]] = {}

    async def _require(self, topic: str, context: AgentRuntimeContext) -> int:
        """The user's id; refuses a user whose role may not see `topic`.

        Called after `_shippers`, where Deliverando accepted the token.
        """
        now = time.monotonic()
        user = self._users.get(context.user_scope)
        if user is None or now - user[0] >= SHIPPERS_TTL_SECONDS:
            rows = await self._database.select(_USER_SQL, {"token": context.access_token})
            if not rows:
                raise _ReportError("Your permissions could not be checked.")
            user = (now, int(rows[0]["userId"]),
                    frozenset(r["privilege"] for r in rows if r["privilege"]))
            self._users = {
                key: entry for key, entry in self._users.items()
                if now - entry[0] < SHIPPERS_TTL_SECONDS
            }
            self._users[context.user_scope] = user
        privilege, page = _PRIVILEGES[topic]
        if privilege not in user[2]:
            raise _ReportError(
                f"The user's role has no access to the {page} page, which shows this.")
        return user[1]

    # ----------------------------------------------------------------- #
    # One shipment
    # ----------------------------------------------------------------- #

    async def shipment_records(
        self, request: ShipmentRecordsInput, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        sql = {
            "proof_of_delivery": _PROOF_SQL, "packages": _PACKAGES_SQL,
            "changes": _CHANGES_SQL,
        }[request.topic]
        data = await self._reports._for_shipment(
            sql, "records", request.shipment_id, context)
        records = data.pop("records")
        if request.topic == "proof_of_delivery":
            data["deliveries"] = records
            if not records:
                data["note"] = "No completed delivery is recorded."
        elif request.topic == "packages":
            data |= _packages(records)
        else:
            changes = _changes(records)
            data["timesRescheduled"] = sum(
                c["field"] == "deliveryDate" and "from" in c for c in changes)
            data["changes"] = changes[-LISTED:]
            data["note"] = "Status changes are in the tracking history."
            if len(records) == MAX_ROWS:
                data["note"] += f" Only the last {MAX_ROWS} versions were compared."
        return data

    # ----------------------------------------------------------------- #
    # Trips
    # ----------------------------------------------------------------- #

    async def trips(
        self, request: TripReportInput, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        start, last = self._reports._range(request, MAX_RANGE_DAYS)
        params = {
            "shippers": await self._reports._shippers(context),
            "start": start, "end": last + timedelta(1), "limit": request.limit + 1,
        }
        await self._require("trips", context)
        whole = request.measure in {"distance_km", "cost"}
        where = "WHERE t.STATUS <> 7" if request.group_by != "status" else "WHERE 1 = 1"
        own = " AND m.others = 0" if whole else ""
        value = _TRIP_VALUES[request.measure]
        totals = await self._database.select(
            f"SELECT COUNT(*) AS trips, {value} AS value FROM {_USER_TRIPS} {where}{own}",
            params)
        data: dict[str, Any] = {
            "measure": request.measure, "from": start.isoformat(), "to": last.isoformat(),
            "total": _number(totals[0]["value"]), "trips": totals[0]["trips"],
            "meaning": _TRIP_NOTES[request.measure] + " By pick-up date"
            + ("." if request.group_by == "status" else ", without cancelled trips."),
        }
        if whole:
            shared = await self._database.select(
                f"SELECT COUNT(*) AS trips FROM {_USER_TRIPS} {where} AND m.others > 0",
                params)
            if shared[0]["trips"]:
                data["tripsLeftOut"] = shared[0]["trips"]
                data["whyLeftOut"] = "They also carry other companies' shipments."
        if request.group_by is None:
            return data
        key, label = _TRIP_GROUPS[request.group_by]
        in_time = request.group_by in {"day", "month"}
        # A period in time order; otherwise the highest or lowest first.
        order = "key0" if in_time else (
            f"value {'ASC' if request.order == 'lowest' else 'DESC'}, key0")
        if in_time:
            params["limit"] = MAX_ROWS + 1
        rows = await self._database.select(
            f"SELECT {key} AS key0, MAX({label}) AS label, {value} AS value, "
            f"COUNT(*) AS trips FROM {_USER_TRIPS} {_TRIP_JOINS} {where}{own} "
            f"GROUP BY key0 ORDER BY {order} LIMIT %(limit)s",
            params)
        shown = rows[: params["limit"] - 1]
        data["rows"] = [
            {**_plain({request.group_by: row["label"] or "Not recorded"}),
             "value": _number(row["value"]),
             **({} if request.group_by == "trip" or request.measure == "trips"
                else {"trips": row["trips"]})}
            for row in shown
        ]
        data["moreRowsExist"] = len(rows) > len(shown)
        return data

    # ----------------------------------------------------------------- #
    # Drivers, notifications and uploads
    # ----------------------------------------------------------------- #

    async def operations(
        self, request: OperationsReportInput, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        start, last = self._reports._range(request, MAX_RANGE_DAYS)
        params: dict[str, Any] = {
            "shippers": await self._reports._shippers(context),
            "start": start, "end": last + timedelta(1),
        }
        data: dict[str, Any] = {"from": start.isoformat(), "to": last.isoformat()}
        if request.topic == "failed_notifications":
            return data | await self._failed_notifications(request, params)
        params["user"] = await self._require(request.topic, context)
        if request.topic == "upload_errors":
            return data | await self._upload_errors(params)
        return data | await self._drivers(request, params)

    async def _drivers(
        self, request: OperationsReportInput, params: dict[str, Any]
    ) -> dict[str, Any]:
        condition = ""
        if request.driver:
            name = request.driver.strip().lstrip("#")
            condition = ("AND t.DRIVER_ID = %(driver)s" if name.isdecimal()
                         else "AND u.FIRST_NAME1 = %(driver)s")
            params["driver"] = int(name) if name.isdecimal() else name
        rows = await self._database.select(_DRIVERS_SQL.format(driver=condition), params)
        scope = "Drivers who had a trip with the user's shipments in this period."
        if request.topic == "driver_scores":
            rows.sort(key=lambda r: (-(r["score"] or 0), r["driver"] or ""))
            return {
                "meaning": scope + " Score: the driver's current one, up to 100.",
                "totalDrivers": len(rows),
                "drivers": [_plain({k: r[k] for k in ("driver", "score", "trips")})
                            for r in rows[:LISTED]],
            }
        today = report_tools._today()
        until = today + timedelta(request.within_days)
        documents = [
            {"driver": row["driver"], "document": document, "expires": row[column],
             "expired": row[column] < today}
            for row in rows
            for document, column in (
                ("driving licence", "licenceExpires"),
                ("vehicle inspection", "inspectionExpires"),
                ("vehicle registration", "registrationExpires"))
            if isinstance(row[column], date) and row[column] <= until
        ]
        # What is about to expire first, then what already has, latest first.
        documents.sort(key=lambda d: (
            d["expired"], (d["expires"] - today).days * (-1 if d["expired"] else 1)))
        return {
            "meaning": f"{scope} Documents expired or expiring by {until.isoformat()}.",
            "expiringSoon": sum(not d["expired"] for d in documents),
            "alreadyExpired": sum(d["expired"] for d in documents),
            "documents": [_plain(d) for d in documents[:LISTED]],
        }

    async def _failed_notifications(
        self, request: OperationsReportInput, params: dict[str, Any]
    ) -> dict[str, Any]:
        condition = ""
        if request.shipment_id is not None:
            condition = "AND s.SHIPMENT_ID = %(shipment)s"
            params["shipment"] = request.shipment_id
        rows = await self._database.select(
            _NOTIFICATIONS_SQL.format(shipment=condition), params)
        for row in rows:
            row["reason"] = _mail_error(row.pop("error"))
        return {
            "meaning": "Emails about the user's shipments that could not be sent. "
            "Emails that do not name a shipment are not included.",
            "totalFailed": len(rows), "moreExist": len(rows) == 1000,
            "reasons": dict(Counter(row["reason"] for row in rows).most_common()),
            "latest": [_plain(row) for row in rows[:LISTED]],
        }

    async def _upload_errors(self, params: dict[str, Any]) -> dict[str, Any]:
        rows = await self._database.select(_UPLOADS_SQL, params)
        for row in rows:
            row["error"] = " ".join((row["error"] or "").split()) or "No reason recorded"
        return {
            "meaning": "Rows of files uploaded in the web app that were refused.",
            "totalRows": len(rows), "moreExist": len(rows) == 1000,
            "errors": dict(Counter(row["error"] for row in rows).most_common(10)),
            "latest": [_plain(row) for row in rows[:LISTED]],
        }


def _number(value: Any) -> int | float:
    number = float(value or 0)
    return int(number) if number.is_integer() else number


def _packages(records: list[dict[str, Any]]) -> dict[str, Any]:
    """The latest scan of each package; a new trip scans them again."""
    latest: dict[Any, dict[str, Any]] = {}
    for i, record in enumerate(records):  # newest first
        record.pop("declared", None) if i else None
        latest.setdefault(record.get("barcode") or f"scan {i}", record)
    declared = records[0].pop("declared", None) if records else None
    packages = list(latest.values())
    for package in packages:
        package["delivered"] = bool(package.get("delivered"))
    data: dict[str, Any] = {
        "packagesOfShipment": declared, "scanned": len(packages),
        "delivered": sum(p["delivered"] for p in packages), "packages": packages[:LISTED],
    }
    if not packages:
        data = {"scanned": 0, "note": "No package of this shipment was scanned."}
    return data


def _changes(versions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What differs from each saved version to the next, oldest first."""
    versions = versions[::-1]
    changes = []
    for before, after in zip(versions, versions[1:], strict=False):
        for field in sorted((before.keys() | after.keys()) - {"changedAt", "changedBy"}):
            old, new = before.get(field), after.get(field)
            if old == new:
                continue
            changes.append({
                key: value for key, value in (
                    ("field", field), ("from", old), ("to", new),
                    ("at", after.get("changedAt")), ("by", after.get("changedBy")),
                ) if value is not None
            })
    return changes


def _mail_error(text: str | None) -> str:
    """A safe wording: the original can name servers and addresses."""
    lowered = (text or "").casefold()
    if "authentication" in lowered:
        return "the mail server refused the login"
    if "address" in lowered:
        return "the email address is not valid"
    if "connect" in lowered or "mail server" in lowered:
        return "the mail server could not be reached"
    return "an error while preparing the email" if lowered else "no reason recorded"


def _linked(
    page: str | None, result: dict[str, Any], context: AgentRuntimeContext
) -> dict[str, Any]:
    """Offer the web app page that shows the same; its privilege was checked."""
    if page is not None and result["ok"]:
        context.display.add(context.thread_id, context.turn_id, page_block(page))
    return result


def create_operations_tools(
    reports: ReportTools, database: ShipmentDatabase
) -> list[BaseTool]:
    operations = OperationsTools(reports, database)

    @tool(args_schema=ShipmentRecordsInput)
    async def get_shipment_records(
        shipment_id: str, topic: RecordTopic, runtime: ToolRuntime[AgentRuntimeContext]
    ) -> dict[str, Any]:
        """One shipment's proof of delivery (who received it, photos, distance
        from the address), package scans, or edits (old and new values)."""
        request = ShipmentRecordsInput(shipment_id=shipment_id, topic=topic)
        return _shown(
            "get_shipment_records",
            await _answer(operations.shipment_records(request, runtime.context)),
            runtime.context,
        )

    @tool(args_schema=TripReportInput)
    async def get_trip_report(
        runtime: ToolRuntime[AgentRuntimeContext], **choices: Any
    ) -> dict[str, Any]:
        """Number, stops, distance or cost of trips, optionally ranked or grouped."""
        result = await _answer(
            operations.trips(TripReportInput(**choices), runtime.context))
        return _linked("trips", result, runtime.context)

    @tool(args_schema=OperationsReportInput)
    async def get_operations_report(
        runtime: ToolRuntime[AgentRuntimeContext], **choices: Any
    ) -> dict[str, Any]:
        """Driver scores, expiring driver and vehicle documents, notifications
        that failed, or rows refused in web app file uploads."""
        request = OperationsReportInput(**choices)
        result = await _answer(operations.operations(request, runtime.context))
        return _linked(_PAGES.get(request.topic), result, runtime.context)

    return [get_shipment_records, get_trip_report, get_operations_report]
