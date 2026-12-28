"""Environment-backed application settings."""

from dataclasses import dataclass, field
import os
from typing import Mapping
from urllib.parse import urlsplit

from dotenv import load_dotenv


class ConfigurationError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


SUPPORTED_LLM_PROVIDERS = ("anthropic", "groq")
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str
    claude_model: str
    deliverando_api_url: str
    angular_origin: str
    llm_provider: str = "anthropic"
    groq_api_key: str | None = None
    groq_model: str = DEFAULT_GROQ_MODEL
    shipment_details_path: str | None = None
    shipment_list_path: str | None = None
    shipment_tracking_path: str | None = None
    shipment_status_options_path: str | None = None
    auth_validation_path: str | None = None
    login_path: str | None = None
    shipment_id_param: str | None = None
    tracking_id_param: str | None = None
    # Write actions (create shipment, change status). Both stay disabled until
    # their paths are configured; the lookups below support them.
    shipment_create_path: str | None = None
    shipment_status_update_path: str | None = None
    update_status_options_path: str | None = None
    cancel_codes_path: str | None = None
    failed_codes_path: str | None = None
    shippers_path: str | None = None
    states_path: str | None = None
    zones_path: str | None = None
    package_types_path: str | None = None
    package_type_path: str | None = None
    geocode_path: str | None = None
    # Shipment types (Standard, Transfer, Spot, Reverse). Optional: without the
    # first, the four types are assumed enabled with the web app's fixed ids;
    # without the second, every shipper is offered for every type; without the
    # third, the shipper's maximum number of packages is not checked.
    shipment_types_path: str | None = None
    shippers_by_type_path: str | None = None
    operational_params_path: str | None = None
    request_timeout_seconds: float = 15.0
    # Database (CHAT_DB_*) for read-only shipment reports and for the chat
    # history, kept in the chatbot_* tables. Both are off until set.
    db_host: str | None = None
    db_port: int = 3306
    db_name: str | None = None
    db_user: str | None = None
    db_password: str | None = field(default=None, repr=False)

    @property
    def reports_enabled(self) -> bool:
        # Without the shippers path a report could not be limited to the user's data.
        return self.db_host is not None and self.shippers_path is not None

    @property
    def history_enabled(self) -> bool:
        return self.db_host is not None

    @property
    def status_update_enabled(self) -> bool:
        return self.shipment_status_update_path is not None

    @property
    def shipment_create_enabled(self) -> bool:
        return self.shipment_create_path is not None

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        if environ is None:
            load_dotenv()
            environ = os.environ

        provider = environ.get("LLM_PROVIDER", "anthropic").strip().lower()
        if provider not in SUPPORTED_LLM_PROVIDERS:
            raise ConfigurationError(
                "LLM_PROVIDER must be one of: " + ", ".join(SUPPORTED_LLM_PROVIDERS)
            )
        required = {
            "DELIVERANDO_API_URL": environ.get("DELIVERANDO_API_URL", "").strip(),
            "ANGULAR_ORIGIN": environ.get("ANGULAR_ORIGIN", "").strip(),
        }
        if provider == "anthropic":
            required["ANTHROPIC_API_KEY"] = environ.get("ANTHROPIC_API_KEY", "").strip()
            required["CLAUDE_MODEL"] = environ.get("CLAUDE_MODEL", "").strip()
        else:
            required["GROQ_API_KEY"] = environ.get("GROQ_API_KEY", "").strip()
        missing = [name for name, value in required.items() if not value]
        missing.extend(
            name for name, value in required.items() if value and _is_placeholder(value)
        )
        if missing:
            raise ConfigurationError(
                "Missing or placeholder environment variables: " + ", ".join(missing)
            )

        api_url = required["DELIVERANDO_API_URL"]
        parsed_api_url = urlsplit(api_url)
        if parsed_api_url.scheme not in {"http", "https"} or not parsed_api_url.netloc:
            raise ConfigurationError(
                "DELIVERANDO_API_URL must be an absolute HTTP(S) URL."
            )

        origin = required["ANGULAR_ORIGIN"].rstrip("/")
        parsed_origin = urlsplit(origin)
        if parsed_origin.scheme not in {"http", "https"} or not parsed_origin.netloc:
            raise ConfigurationError(
                "ANGULAR_ORIGIN must be an absolute HTTP(S) origin."
            )

        try:
            timeout = float(environ.get("DELIVERANDO_REQUEST_TIMEOUT_SECONDS", "15"))
        except ValueError as exc:
            raise ConfigurationError(
                "DELIVERANDO_REQUEST_TIMEOUT_SECONDS must be a positive number."
            ) from exc
        if timeout <= 0:
            raise ConfigurationError(
                "DELIVERANDO_REQUEST_TIMEOUT_SECONDS must be a positive number."
            )

        database = {
            name: environ.get(name, "").strip()
            for name in ("CHAT_DB_HOST", "CHAT_DB_NAME", "CHAT_DB_USER", "CHAT_DB_PASSWORD")
        }
        if any(database.values()) and not all(database.values()):
            raise ConfigurationError(
                "Missing database variables: "
                + ", ".join(name for name, value in database.items() if not value)
            )
        db_port = environ.get("CHAT_DB_PORT", "").strip() or "3306"
        if not db_port.isdecimal() or not 0 < int(db_port) < 65536:
            raise ConfigurationError("CHAT_DB_PORT must be a port number.")

        return cls(
            anthropic_api_key=environ.get("ANTHROPIC_API_KEY", "").strip(),
            claude_model=environ.get("CLAUDE_MODEL", "").strip(),
            llm_provider=provider,
            groq_api_key=_optional(environ, "GROQ_API_KEY"),
            groq_model=_optional(environ, "GROQ_MODEL") or DEFAULT_GROQ_MODEL,
            deliverando_api_url=api_url.rstrip("/"),
            angular_origin=origin,
            shipment_details_path=_optional(
                environ, "DELIVERANDO_SHIPMENT_DETAILS_PATH"
            ),
            shipment_list_path=_optional(environ, "DELIVERANDO_SHIPMENT_LIST_PATH"),
            shipment_tracking_path=_optional(
                environ, "DELIVERANDO_SHIPMENT_TRACKING_PATH"
            ),
            shipment_status_options_path=_optional(
                environ, "DELIVERANDO_SHIPMENT_STATUS_OPTIONS_PATH"
            ),
            auth_validation_path=_optional(environ, "DELIVERANDO_AUTH_VALIDATION_PATH"),
            login_path=_optional(environ, "DELIVERANDO_LOGIN_PATH"),
            shipment_id_param=_optional(environ, "DELIVERANDO_SHIPMENT_ID_PARAM"),
            tracking_id_param=_optional(environ, "DELIVERANDO_TRACKING_ID_PARAM"),
            shipment_create_path=_optional(environ, "DELIVERANDO_SHIPMENT_CREATE_PATH"),
            shipment_status_update_path=_optional(
                environ, "DELIVERANDO_SHIPMENT_STATUS_UPDATE_PATH"
            ),
            update_status_options_path=_optional(
                environ, "DELIVERANDO_UPDATE_STATUS_OPTIONS_PATH"
            ),
            cancel_codes_path=_optional(environ, "DELIVERANDO_CANCEL_CODES_PATH"),
            failed_codes_path=_optional(environ, "DELIVERANDO_FAILED_CODES_PATH"),
            shippers_path=_optional(environ, "DELIVERANDO_SHIPPERS_PATH"),
            states_path=_optional(environ, "DELIVERANDO_STATES_PATH"),
            zones_path=_optional(environ, "DELIVERANDO_ZONES_PATH"),
            package_types_path=_optional(environ, "DELIVERANDO_PACKAGE_TYPES_PATH"),
            package_type_path=_optional(environ, "DELIVERANDO_PACKAGE_TYPE_PATH"),
            geocode_path=_optional(environ, "DELIVERANDO_GEOCODE_PATH"),
            shipment_types_path=_optional(environ, "DELIVERANDO_SHIPMENT_TYPES_PATH"),
            shippers_by_type_path=_optional(
                environ, "DELIVERANDO_SHIPPERS_BY_TYPE_PATH"
            ),
            operational_params_path=_optional(
                environ, "DELIVERANDO_OPERATIONAL_PARAMS_PATH"
            ),
            request_timeout_seconds=timeout,
            db_host=database["CHAT_DB_HOST"] or None,
            db_port=int(db_port),
            db_name=database["CHAT_DB_NAME"] or None,
            db_user=database["CHAT_DB_USER"] or None,
            db_password=database["CHAT_DB_PASSWORD"] or None,
        )


def _optional(environ: Mapping[str, str], name: str) -> str | None:
    value = environ.get(name, "").strip()
    return value or None


def _is_placeholder(value: str) -> bool:
    lowered = value.lower()
    return lowered.startswith(("replace-", "replace_", "your-", "your_", "placeholder"))
