"""Validated, read-only shipment tools exposed to the LangGraph agent.

The request and response shapes mirror the Deliverando web app's own calls
(`shipment.service.ts`): shipment numbers are numeric `shipmentId`s, details
come from `get-shipment-info`, history from `shipment-history`, and lists from
the `shipment-list-page` search, which takes a filter body.
"""

from datetime import date
from typing import Any

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolRuntime
from pydantic import BaseModel, Field, field_validator, model_validator

from app.agent.context import AgentRuntimeContext
from app.agent.display import read_block
from app.services.deliverando_api import (
    DeliverandoAPIError,
    DeliverandoAPIService,
    DeliverandoNotFoundError,
    EndpointName,
)

DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

STATUS_FIELDS = (
    "shipmentId",
    "statuslabel",
    "deliverAttempts",
    "deliveryDateString",
    "deliverDate",
    "failedCode",
    "failedDescription",
    "failedCodeDescription",
    "statusChangeReason",
    "updatedDateString",
    "customerOrder",
    "shipperName",
    "addressState",
    "addressZone",
)
HISTORY_FIELDS = (
    "statusEn",
    "statusCl",
    "updatedDateString",
    "deliveryAttempts",
    "deliverDate",
    "nextDeliveryDate",
    "failedCode",
    "failedDescription",
    "updatedBy",
    "addressCity",
    "addressState",
)
LIST_ITEM_FIELDS = (
    "shipmentId",
    "statusEn",
    "customerOrder",
    "customerRef1",
    "shipmentType",
    "createdDateString",
    "deliveryDateString",
    "targetDelivery",
    "nextDeliveryDate",
    "deliverAttempts",
    "companyShortName",
    "shipperInfo",
    "addressStateZone",
    "tripID",
)


class ShipmentIdInput(BaseModel):
    shipment_id: str = Field(
        min_length=1,
        max_length=20,
        description="Numeric Deliverando shipment number, e.g. 734407.",
    )

    @field_validator("shipment_id")
    @classmethod
    def require_numeric(cls, value: str) -> str:
        value = value.strip().lstrip("#").strip()
        if not value.isdigit():
            raise ValueError("shipment_id must be a numeric shipment number")
        return value


class ShipmentListInput(BaseModel):
    status: str | None = Field(
        default=None,
        max_length=100,
        description="Status name (English or Spanish), status code, or status id.",
    )
    customer_order: str | None = Field(default=None, max_length=100)
    created_from: date | None = None
    created_to: date | None = None
    delivery_from: date | None = None
    delivery_to: date | None = None
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE)

    @field_validator("status", "customer_order")
    @classmethod
    def normalize_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None

    @model_validator(mode="after")
    def validate_date_ranges(self) -> "ShipmentListInput":
        for start, end, name in (
            (self.created_from, self.created_to, "created"),
            (self.delivery_from, self.delivery_to, "delivery"),
        ):
            if start and end and start > end:
                raise ValueError(f"{name}_from must be on or before {name}_to")
        return self


class LatestShipmentsInput(BaseModel):
    limit: int = Field(default=10, ge=1, le=MAX_PAGE_SIZE)


def _format_filter_date(value: date | None) -> str | None:
    """Format a date the way the web app's list filter does ('DD MMM YYYY')."""
    if value is None:
        return None
    return f"{value.day:02d} {_MONTHS[value.month - 1]} {value.year}"


def _pick(record: Any, fields: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(record, dict):
        return {}
    return {
        name: record[name]
        for name in fields
        if record.get(name) not in (None, "", [])
    }


def _without_empty(record: Any) -> Any:
    if not isinstance(record, dict):
        return record
    return {key: value for key, value in record.items() if value not in (None, "", [])}


def _error(exc: DeliverandoAPIError) -> dict[str, Any]:
    return {"ok": False, "error": str(exc)}


def _not_found(shipment_id: str) -> dict[str, Any]:
    return {"ok": False, "error": f"Shipment {shipment_id} was not found."}


def _default_list_body() -> dict[str, Any]:
    return {
        "shipmentId": None,
        "deliveryDateFilterFrom": None,
        "deliveryDateFilterTo": None,
        "createdDateFilterFrom": None,
        "createdDateFilterTo": None,
        "targetDateFilterFrom": None,
        "targetDateFilterTo": None,
        "deliveryStartTime": "",
        "deliveryAttempt": "",
        "deliveryAttemptOperator": "",
        "startTimeOperator": "",
        "deliveryEndTime": "",
        "tripFrom": "",
        "tripTo": "",
        "includeBlankTrips": False,
        "endTimeOperator": "",
        "company": "",
        "shipper": "",
        "status": "",
        "shippentType": "",
        "shipmentNumberFrom": None,
        "shipmentNumberTo": None,
        "order": "",
        "startIndex": 0,
        "maxResults": DEFAULT_PAGE_SIZE,
        "isSort": False,
        "sortOrder": None,
        "sortColumn": None,
        "flowId": None,
    }


class ShipmentTools:
    """Read-only shipment operations against fixed, configured endpoints."""

    def __init__(self, api: DeliverandoAPIService) -> None:
        self._api = api

    @staticmethod
    def _parameter_error(name: str) -> dict[str, Any]:
        return {
            "ok": False,
            "error": f"The Deliverando query parameter for {name} has not been configured.",
        }

    async def _fetch_shipment(
        self, shipment_id: str, token: str
    ) -> dict[str, Any] | None:
        param = self._api.settings.shipment_id_param
        if param is None:
            raise _MissingParameter("shipment ID")
        result = await self._api.get(
            EndpointName.SHIPMENT_DETAILS, token, {param: shipment_id}
        )
        data = result.data
        if isinstance(data, dict) and data:
            return data
        return None

    async def get_shipment_status(
        self, shipment_id: str, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        try:
            shipment = await self._fetch_shipment(shipment_id, context.access_token)
        except _MissingParameter as exc:
            return self._parameter_error(exc.name)
        except DeliverandoNotFoundError:
            return _not_found(shipment_id)
        except DeliverandoAPIError as exc:
            return _error(exc)
        if shipment is None:
            return _not_found(shipment_id)

        status = _pick(shipment, STATUS_FIELDS)
        if "statuslabel" not in status and shipment.get("status") is not None:
            label = await self._status_label(shipment["status"], context.access_token)
            if label:
                status["statuslabel"] = label
        return {"ok": True, "data": status}

    async def get_shipment_details(
        self, shipment_id: str, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        try:
            shipment = await self._fetch_shipment(shipment_id, context.access_token)
        except _MissingParameter as exc:
            return self._parameter_error(exc.name)
        except DeliverandoNotFoundError:
            return _not_found(shipment_id)
        except DeliverandoAPIError as exc:
            return _error(exc)
        if shipment is None:
            return _not_found(shipment_id)
        return {"ok": True, "data": _without_empty(shipment)}

    async def get_shipment_tracking_history(
        self, shipment_id: str, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        settings = self._api.settings
        param = settings.tracking_id_param or settings.shipment_id_param
        if param is None:
            return self._parameter_error("shipment ID")
        try:
            result = await self._api.get(
                EndpointName.SHIPMENT_TRACKING,
                context.access_token,
                {param: shipment_id},
            )
        except DeliverandoNotFoundError:
            return _not_found(shipment_id)
        except DeliverandoAPIError as exc:
            return _error(exc)
        events = result.data if isinstance(result.data, list) else []
        if not events:
            return {"ok": True, "data": {"shipmentId": shipment_id, "events": []}}
        return {
            "ok": True,
            "data": {
                "shipmentId": shipment_id,
                "events": [_pick(event, HISTORY_FIELDS) for event in events],
            },
        }

    async def get_shipment_list(
        self, filters: ShipmentListInput, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        body = _default_list_body()
        if filters.status is not None:
            status_id = await self._resolve_status_id(
                filters.status, context.access_token
            )
            if status_id is None:
                return {
                    "ok": False,
                    "error": f"Unknown shipment status '{filters.status}'.",
                }
            body["status"] = status_id
        if filters.customer_order is not None:
            body["order"] = filters.customer_order
        body["createdDateFilterFrom"] = _format_filter_date(filters.created_from)
        body["createdDateFilterTo"] = _format_filter_date(filters.created_to)
        body["deliveryDateFilterFrom"] = _format_filter_date(filters.delivery_from)
        body["deliveryDateFilterTo"] = _format_filter_date(filters.delivery_to)
        body["startIndex"] = (filters.page - 1) * filters.page_size
        body["maxResults"] = filters.page_size
        return await self._search(body, context.access_token)

    async def get_latest_shipments(
        self, limit: int, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        body = _default_list_body()
        body["maxResults"] = limit
        body["isSort"] = True
        body["sortOrder"] = -1
        body["sortColumn"] = "shipmentId"
        return await self._search(body, context.access_token)

    async def _search(self, body: dict[str, Any], token: str) -> dict[str, Any]:
        try:
            result = await self._api.search(EndpointName.SHIPMENT_LIST, token, body)
        except DeliverandoAPIError as exc:
            return _error(exc)
        data = result.data if isinstance(result.data, dict) else {}
        shipments = data.get("shipments") or []
        return {
            "ok": True,
            "data": {
                "totalCount": data.get("totalCount", len(shipments)),
                "returned": len(shipments),
                "shipments": [_pick(item, LIST_ITEM_FIELDS) for item in shipments],
            },
        }

    async def _status_options(self, token: str) -> list[dict[str, Any]]:
        try:
            result = await self._api.get(EndpointName.SHIPMENT_STATUS_OPTIONS, token)
        except DeliverandoAPIError:
            return []
        return [item for item in (result.data or []) if isinstance(item, dict)]

    async def _status_label(self, status_id: Any, token: str) -> str | None:
        for option in await self._status_options(token):
            if str(option.get("id")) == str(status_id):
                return option.get("enUS") or option.get("esCL")
        return None

    async def _resolve_status_id(self, status: str, token: str) -> int | str | None:
        if status.isdigit():
            return int(status)
        wanted = status.casefold()
        for option in await self._status_options(token):
            names = (option.get("enUS"), option.get("esCL"), option.get("code"))
            if any(isinstance(n, str) and n.casefold() == wanted for n in names):
                return option.get("id")
        return None


class _MissingParameter(Exception):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name


def _shown(
    tool_name: str, result: dict[str, Any], context: AgentRuntimeContext
) -> dict[str, Any]:
    """Record the result as a card or table for the answer; return it unchanged."""
    block = read_block(tool_name, result)
    if block is not None:
        context.display.add(context.thread_id, context.turn_id, block)
    return result


def create_shipment_tools(api: DeliverandoAPIService) -> list[BaseTool]:
    """Build the agent tools, injecting auth only through graph runtime context."""
    shipment_tools = ShipmentTools(api)

    @tool(args_schema=ShipmentIdInput)
    async def get_shipment_status(
        shipment_id: str, runtime: ToolRuntime[AgentRuntimeContext]
    ) -> dict[str, Any]:
        """Get the current status of one shipment by its numeric shipment number."""
        return _shown(
            "get_shipment_status",
            await shipment_tools.get_shipment_status(shipment_id, runtime.context),
            runtime.context,
        )

    @tool(args_schema=ShipmentIdInput)
    async def get_shipment_details(
        shipment_id: str, runtime: ToolRuntime[AgentRuntimeContext]
    ) -> dict[str, Any]:
        """Get full details (recipient, address, packages, dates) of one shipment."""
        return _shown(
            "get_shipment_details",
            await shipment_tools.get_shipment_details(shipment_id, runtime.context),
            runtime.context,
        )

    @tool(args_schema=ShipmentListInput)
    async def get_shipment_list(
        runtime: ToolRuntime[AgentRuntimeContext],
        status: str | None = None,
        customer_order: str | None = None,
        created_from: date | None = None,
        created_to: date | None = None,
        delivery_from: date | None = None,
        delivery_to: date | None = None,
        page: int = 1,
        page_size: int = DEFAULT_PAGE_SIZE,
    ) -> dict[str, Any]:
        """Search shipments by status, customer order number, or date ranges."""
        filters = ShipmentListInput(
            status=status,
            customer_order=customer_order,
            created_from=created_from,
            created_to=created_to,
            delivery_from=delivery_from,
            delivery_to=delivery_to,
            page=page,
            page_size=page_size,
        )
        return _shown(
            "get_shipment_list",
            await shipment_tools.get_shipment_list(filters, runtime.context),
            runtime.context,
        )

    @tool(args_schema=ShipmentIdInput)
    async def get_shipment_tracking_history(
        shipment_id: str, runtime: ToolRuntime[AgentRuntimeContext]
    ) -> dict[str, Any]:
        """Get the status-change history of one shipment by its shipment number."""
        return _shown(
            "get_shipment_tracking_history",
            await shipment_tools.get_shipment_tracking_history(
                shipment_id, runtime.context
            ),
            runtime.context,
        )

    @tool(args_schema=LatestShipmentsInput)
    async def get_latest_shipments(
        runtime: ToolRuntime[AgentRuntimeContext], limit: int = 10
    ) -> dict[str, Any]:
        """Get the most recently created shipments, newest first."""
        return _shown(
            "get_latest_shipments",
            await shipment_tools.get_latest_shipments(limit, runtime.context),
            runtime.context,
        )

    return [
        get_shipment_status,
        get_shipment_details,
        get_shipment_list,
        get_shipment_tracking_history,
        get_latest_shipments,
    ]
