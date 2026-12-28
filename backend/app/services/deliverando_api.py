"""HTTP integration with explicitly configured Deliverando API endpoints.

Reads use GET (plus two read-only POSTs). The only writes are creating a
shipment and changing a shipment's status, and they go through `write`.
"""

from dataclasses import dataclass
from enum import Enum
import logging
from typing import Any
from urllib.parse import urlsplit

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)


class EndpointName(str, Enum):
    AUTH_VALIDATION = "auth_validation"
    SHIPMENT_DETAILS = "shipment_details"
    SHIPMENT_LIST = "shipment_list"
    SHIPMENT_TRACKING = "shipment_tracking"
    SHIPMENT_STATUS_OPTIONS = "shipment_status_options"
    UPDATE_STATUS_OPTIONS = "update_status_options"
    CANCEL_CODES = "cancel_codes"
    FAILED_CODES = "failed_codes"
    SHIPPERS = "shippers"
    STATES = "states"
    ZONES = "zones"
    PACKAGE_TYPES = "package_types"
    PACKAGE_TYPE = "package_type"
    GEOCODE_ADDRESS = "geocode_address"
    SHIPMENT_TYPES = "shipment_types"
    SHIPPERS_BY_TYPE = "shippers_by_type"
    OPERATIONAL_PARAMS = "operational_params"
    SHIPMENT_CREATE = "shipment_create"
    SHIPMENT_STATUS_UPDATE = "shipment_status_update"


# Deliverando exposes its shipment search and address geocoding as POSTs that
# only read data. `search` accepts these and nothing else.
READ_ONLY_POST_ENDPOINTS = frozenset(
    {EndpointName.SHIPMENT_LIST, EndpointName.GEOCODE_ADDRESS}
)
# The only state-changing calls the agent may make, and only through `write`,
# which the tools call after the user has confirmed the action.
WRITE_ENDPOINTS = frozenset(
    {EndpointName.SHIPMENT_CREATE, EndpointName.SHIPMENT_STATUS_UPDATE}
)


class DeliverandoAPIError(RuntimeError):
    """Base class for safe, user-independent Deliverando API errors."""


class EndpointNotConfiguredError(DeliverandoAPIError):
    """Raised when the required API path has not yet been supplied."""


class DeliverandoUnauthorizedError(DeliverandoAPIError):
    """Raised when Deliverando rejects the supplied token."""


class DeliverandoForbiddenError(DeliverandoAPIError):
    """Raised when the user lacks permission for an API operation."""


class DeliverandoNotFoundError(DeliverandoAPIError):
    """Raised when the requested Deliverando resource does not exist."""


class DeliverandoTimeoutError(DeliverandoAPIError):
    """Raised when a Deliverando API call times out."""


class DeliverandoUnavailableError(DeliverandoAPIError):
    """Raised when the Deliverando API cannot be reached."""


class DeliverandoRejectedError(DeliverandoAPIError):
    """Raised when Deliverando refuses a write, with its own reason."""


class InvalidAPIResponseError(DeliverandoAPIError):
    """Raised when a Deliverando endpoint returns invalid JSON."""


@dataclass(frozen=True)
class APIResult:
    status_code: int
    data: Any


class DeliverandoAPIService:
    """Shared asynchronous client restricted to explicitly configured read paths."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    @property
    def settings(self) -> Settings:
        return self._settings

    async def open(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._settings.request_timeout_seconds,
                transport=self._transport,
                # Reconnecting costs about a second; httpx drops idle ones after 5 s.
                limits=httpx.Limits(
                    max_connections=100,
                    max_keepalive_connections=20,
                    keepalive_expiry=50,
                ),
            )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def validate_bearer_token(self, token: str) -> None:
        """Validate a token through the explicitly configured auth-check GET endpoint."""
        await self._get(EndpointName.AUTH_VALIDATION, token, {}, parse_json=False)

    async def login(self, credentials: dict[str, Any]) -> APIResult:
        """Forward user credentials to the configured Deliverando login endpoint.

        Deliverando's status code and JSON body are returned unchanged so the
        caller can relay them. Credentials are never logged.
        """
        if self._client is None:
            raise DeliverandoUnavailableError(
                "The Deliverando client is not available."
            )
        if self._settings.login_path is None:
            raise EndpointNotConfiguredError(
                "The Deliverando login endpoint has not been configured."
            )
        url = _configured_url(
            self._settings.deliverando_api_url, self._settings.login_path
        )
        try:
            response = await self._client.post(
                url,
                json=credentials,
                headers={"Accept": "application/json"},
            )
        except httpx.TimeoutException as exc:
            logger.warning("Deliverando login timed out.")
            raise DeliverandoTimeoutError(
                "The Deliverando API request timed out."
            ) from exc
        except httpx.RequestError as exc:
            logger.warning("Deliverando login failed (%s).", type(exc).__name__)
            raise DeliverandoUnavailableError(
                "The Deliverando API could not be reached."
            ) from exc

        try:
            data = response.json() if response.content else None
        except ValueError as exc:
            logger.warning("Deliverando login returned invalid JSON.")
            raise InvalidAPIResponseError(
                "The Deliverando API returned an invalid response."
            ) from exc
        return APIResult(status_code=response.status_code, data=data)

    async def get(
        self,
        endpoint: EndpointName,
        token: str,
        params: dict[str, Any] | None = None,
    ) -> APIResult:
        """Call one of the configured business endpoints using GET."""
        return await self._request(
            "GET", endpoint, token, params=params or {}, parse_json=True
        )

    async def search(
        self,
        endpoint: EndpointName,
        token: str,
        body: dict[str, Any],
    ) -> APIResult:
        """POST a search body to a read-only search endpoint."""
        if endpoint not in READ_ONLY_POST_ENDPOINTS:
            raise ValueError(f"POST is not permitted for endpoint {endpoint.value}.")
        return await self._request("POST", endpoint, token, json=body, parse_json=True)

    async def write(
        self,
        endpoint: EndpointName,
        token: str,
        *,
        json: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> APIResult:
        """POST a state-changing request to one of the two write endpoints."""
        if endpoint not in WRITE_ENDPOINTS:
            raise ValueError(f"Writes are not permitted for endpoint {endpoint.value}.")
        return await self._request(
            "POST", endpoint, token, json=json, files=files, parse_json=True
        )

    async def _get(
        self,
        endpoint: EndpointName,
        token: str,
        params: dict[str, Any],
        *,
        parse_json: bool,
    ) -> APIResult:
        return await self._request(
            "GET", endpoint, token, params=params, parse_json=parse_json
        )

    async def _request(
        self,
        method: str,
        endpoint: EndpointName,
        token: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        parse_json: bool,
    ) -> APIResult:
        if self._client is None:
            raise DeliverandoUnavailableError(
                "The Deliverando client is not available."
            )

        path = self._endpoint_path(endpoint)
        url = _configured_url(self._settings.deliverando_api_url, path)
        try:
            response = await self._client.request(
                method,
                url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                },
                params=params,
                json=json,
                files=files,
            )
        except httpx.TimeoutException as exc:
            logger.warning(
                "Deliverando %s timed out for endpoint %s.", method, endpoint.value
            )
            raise DeliverandoTimeoutError(
                "The Deliverando API request timed out."
            ) from exc
        except httpx.RequestError as exc:
            logger.warning(
                "Deliverando %s failed for endpoint %s (%s).",
                method,
                endpoint.value,
                type(exc).__name__,
            )
            raise DeliverandoUnavailableError(
                "The Deliverando API could not be reached."
            ) from exc

        if response.status_code in (401, 403, 404):
            logger.warning(
                "Deliverando %s returned HTTP %s for endpoint %s.",
                method,
                response.status_code,
                endpoint.value,
            )
        if response.status_code == 401:
            raise DeliverandoUnauthorizedError("Deliverando rejected the access token.")
        if response.status_code == 403:
            raise DeliverandoForbiddenError(
                "The user is not permitted to access this resource."
            )
        if response.status_code == 404:
            raise DeliverandoNotFoundError(
                "The requested Deliverando resource was not found."
            )
        if endpoint in WRITE_ENDPOINTS and 400 <= response.status_code < 500:
            logger.warning(
                "Deliverando %s returned HTTP %s for endpoint %s.",
                method,
                response.status_code,
                endpoint.value,
            )
            raise DeliverandoRejectedError(
                _error_reason(response)
                or "Deliverando rejected the request."
            )
        if not 200 <= response.status_code < 300:
            logger.warning(
                "Deliverando %s returned HTTP %s for endpoint %s.",
                method,
                response.status_code,
                endpoint.value,
            )
            raise DeliverandoUnavailableError(
                "The Deliverando API returned an unsuccessful response."
            )

        if not parse_json or not response.content:
            return APIResult(status_code=response.status_code, data=None)
        try:
            data = response.json()
        except ValueError as exc:
            if endpoint in WRITE_ENDPOINTS:
                # Some write endpoints answer 2xx with a plain-text body.
                return APIResult(
                    status_code=response.status_code, data=response.text[:500]
                )
            logger.warning(
                "Deliverando returned invalid JSON for endpoint %s.", endpoint.value
            )
            raise InvalidAPIResponseError(
                "The Deliverando API returned an invalid response."
            ) from exc
        return APIResult(status_code=response.status_code, data=data)

    def _endpoint_path(self, endpoint: EndpointName) -> str:
        paths = {
            EndpointName.AUTH_VALIDATION: self._settings.auth_validation_path,
            EndpointName.SHIPMENT_DETAILS: self._settings.shipment_details_path,
            EndpointName.SHIPMENT_LIST: self._settings.shipment_list_path,
            EndpointName.SHIPMENT_TRACKING: self._settings.shipment_tracking_path,
            EndpointName.SHIPMENT_STATUS_OPTIONS: (
                self._settings.shipment_status_options_path
            ),
            EndpointName.UPDATE_STATUS_OPTIONS: (
                self._settings.update_status_options_path
                or self._settings.shipment_status_options_path
            ),
            EndpointName.CANCEL_CODES: self._settings.cancel_codes_path,
            EndpointName.FAILED_CODES: self._settings.failed_codes_path,
            EndpointName.SHIPPERS: self._settings.shippers_path,
            EndpointName.STATES: self._settings.states_path,
            EndpointName.ZONES: self._settings.zones_path,
            EndpointName.PACKAGE_TYPES: self._settings.package_types_path,
            EndpointName.PACKAGE_TYPE: self._settings.package_type_path,
            EndpointName.GEOCODE_ADDRESS: self._settings.geocode_path,
            EndpointName.SHIPMENT_TYPES: self._settings.shipment_types_path,
            EndpointName.SHIPPERS_BY_TYPE: self._settings.shippers_by_type_path,
            EndpointName.OPERATIONAL_PARAMS: self._settings.operational_params_path,
            EndpointName.SHIPMENT_CREATE: self._settings.shipment_create_path,
            EndpointName.SHIPMENT_STATUS_UPDATE: (
                self._settings.shipment_status_update_path
            ),
        }
        path = paths[endpoint]
        if path is None:
            raise EndpointNotConfiguredError(
                f"The Deliverando {endpoint.value} endpoint has not been configured."
            )
        return path


def _configured_url(base_url: str, path: str) -> str:
    parsed = urlsplit(path)
    if (
        not path.startswith("/")
        or parsed.scheme
        or parsed.netloc
        or parsed.query
        or parsed.fragment
        or "\\" in path
        or any(part in {".", ".."} for part in parsed.path.split("/"))
    ):
        raise EndpointNotConfiguredError(
            "Configured Deliverando endpoint paths must be relative absolute paths."
        )
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


def _error_reason(response: httpx.Response) -> str | None:
    """Return Deliverando's own short explanation of a rejected write, if any."""
    try:
        body = response.json()
    except ValueError:
        return None
    if isinstance(body, dict):
        for key in ("details", "message", "error", "errorMessage"):
            value = body.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:300]
    return None
