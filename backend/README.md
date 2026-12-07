# Deliverando AI Agent (Phase 1)

FastAPI backend for shipment queries, plus (when configured) creating shipments
and changing a shipment's status from the chat. It forwards the authenticated
user's token to configured Deliverando endpoints and uses an LLM through a
LangGraph-backed agent to understand questions and summarize returned data.
No Deliverando endpoint paths or response shapes are assumed by this project.

## Setup

Run commands from this `backend` directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate
python -m pip install -r requirements.txt
```

Set the environment variables in `.env`:

| Variable | Required | Description |
| --- | --- | --- |
| `LLM_PROVIDER` | No | `anthropic` (default, Claude) or `groq` (free tier, useful for testing). |
| `ANTHROPIC_API_KEY` | When `anthropic` | Anthropic API key. Never commit a real key. |
| `CLAUDE_MODEL` | When `anthropic` | Claude model identifier available to your account. |
| `GROQ_API_KEY` | When `groq` | Groq API key from console.groq.com. |
| `GROQ_MODEL` | No | Groq model; defaults to `openai/gpt-oss-120b`. |
| `DELIVERANDO_API_URL` | Yes | Deliverando API base URL. |
| `ANGULAR_ORIGIN` | Yes | Exact Angular origin allowed by CORS. |
| `DELIVERANDO_LOGIN_PATH` | For login | Deliverando POST login path (e.g. `/ex-api/authenticate`), used by `POST /api/auth/login`. |
| `DELIVERANDO_AUTH_VALIDATION_PATH` | No | GET endpoint returning 2xx only for a valid token. When empty, Deliverando checks the token on each shipment call instead. |
| `DELIVERANDO_SHIPMENT_DETAILS_PATH` | Yes | Shipment info GET, e.g. `/api/shipment/get-shipment-info` (status and details). |
| `DELIVERANDO_SHIPMENT_LIST_PATH` | Yes | Shipment search POST, e.g. `/api/shipment/shipment-list-page` (list and latest). |
| `DELIVERANDO_SHIPMENT_TRACKING_PATH` | Yes | Status history GET, e.g. `/api/shipment/shipment-history`. |
| `DELIVERANDO_SHIPMENT_STATUS_OPTIONS_PATH` | Yes | Status catalogue GET, e.g. `/api/shipment/shipment-status`. |
| `DELIVERANDO_SHIPMENT_ID_PARAM` | Yes | Shipment number query parameter for the info endpoint (`id`). |
| `DELIVERANDO_TRACKING_ID_PARAM` | No | Shipment number parameter for history (`shipmentId`); defaults to `DELIVERANDO_SHIPMENT_ID_PARAM`. |
| `DELIVERANDO_REQUEST_TIMEOUT_SECONDS` | No | HTTP timeout; defaults to `15`. |

### Write actions (optional)

The chat can change a shipment's status and create shipments, sending the same
requests as the web app's "Update shipment status" dialog and "Create shipment"
page. Each is off until its path is set; with both empty the assistant stays
read-only and is told so.

| Variable | Needed for | Example (QA2) |
| --- | --- | --- |
| `DELIVERANDO_SHIPMENT_STATUS_UPDATE_PATH` | Status change (turns it on) | `/api/web/transport-provider/shipment-update` |
| `DELIVERANDO_UPDATE_STATUS_OPTIONS_PATH` | Status change; falls back to the status catalogue | `/api/shipment/shipment-notification-status` |
| `DELIVERANDO_CANCEL_CODES_PATH` | Status change with a cancel reason | `/api/shipment/get-all-shipment-cancel-codes` |
| `DELIVERANDO_FAILED_CODES_PATH` | Status change to Failed with a reason | `/api/mobile/delivery/get-all-delivery-failure-codes` |
| `DELIVERANDO_SHIPMENT_CREATE_PATH` | Creation (turns it on) | `/api/shipment/save` |
| `DELIVERANDO_SHIPPERS_PATH` | Creation | `/api/shipper/shipper-info` |
| `DELIVERANDO_STATES_PATH` | Creation | `/ex-api/look-up/states` |
| `DELIVERANDO_ZONES_PATH` | Creation (`?stateId=`) | `/ex-api/look-up/zones` |
| `DELIVERANDO_PACKAGE_TYPES_PATH` | Creation | `/api/shipment/shipment-types` |
| `DELIVERANDO_PACKAGE_TYPE_PATH` | Creation (`?id=`) | `/api/shipment/get-package-types-by-id` |
| `DELIVERANDO_GEOCODE_PATH` | Creation | `/api/geocode/address` |

Every write takes two steps (`app/tools/shipment_actions.py`): a `prepare_*`
tool checks the input against Deliverando, stores the exact request and returns
a summary with a confirmation id; `confirm_shipment_action` sends it. The server
refuses a confirmation made while answering the same user message that prepared
it, or from another conversation, so the user always sees the summary and has
to answer before anything changes. Pending actions expire after 15 minutes and
are kept in memory, so a restart discards them.

Use the actual paths and parameter names from the Deliverando API contract.
Paths and query parameter mappings are deliberately blank in `.env`; a requested
operation fails safely until its real path and parameter names are supplied.
Unconfigured or unsafe paths and unmapped query parameters are rejected. The
application does not guess them.

The authentication validation path is intentionally not guessed. Until it is
configured, chat requests fail closed with HTTP 503. It must be an existing
trusted endpoint that validates the token (a mere non-empty Bearer header is
not sufficient). The authentication endpoint's response body is ignored; its
HTTP status must reflect whether the token is valid.

The workspace `.env` is ignored by Git and contains placeholder Anthropic
values. Replace these required values locally before starting the application.

## Run

```powershell
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for Swagger. The service provides:

- `GET /` and `GET /health`
- `POST /api/auth/login` (proxies Deliverando login, returns its token response)
- `POST /api/chat`

Example request:

```json
{
  "message": "What is the status of shipment DN12345?",
  "conversation_id": "browser-session-123"
}
```

Send `Authorization: Bearer <access_token>` with the request. The response is
`{"conversation_id":"...","answer":"..."}`.

## Tests

```powershell
python -m pytest
```

Tests use mocked HTTP transports and do not require live Deliverando or Claude
credentials. The in-memory LangGraph checkpointer is suitable only for a
single-process proof of concept; use a persistent checkpointer before deploying
multiple workers.

## Request flow and file responsibilities

1. `app/main.py` validates settings at startup, configures CORS, and manages the
   shared HTTP client and agent lifecycle.
2. `app/api/chat.py` validates the request and checks the bearer token against
   the configured Deliverando authentication-validation GET endpoint.
3. `app/agent/graph.py` invokes the LangGraph agent. Conversation IDs are
   combined with a one-way token hash so different tokens cannot share memory.
4. `app/agent/context.py` passes the token and API client as runtime context;
   they are not added to model messages or checkpointed conversation state.
5. `app/agent/prompts.py` constrains the agent to evidence-based answers and,
   when writes are enabled, to the prepare / confirm steps.
6. `app/tools/shipment_tools.py` exposes five validated read-only tools;
   `app/tools/shipment_actions.py` adds the write tools when configured.
7. `app/services/deliverando_api.py` calls only explicitly configured paths;
   POSTs that change data are limited to the two write endpoints.
8. `app/models/chat_models.py` defines the validated chat request and response.
9. `app/config.py` loads and validates environment configuration.

## API details still needed

Before live shipment queries can work, provide the real auth-validation path,
shipment status/details/list/tracking paths, latest-shipment path (or confirm
how latest results should be selected), query parameter names, and representative
response examples. The list and latest tool filters must be adjusted if the
existing API has no dedicated latest endpoint.
