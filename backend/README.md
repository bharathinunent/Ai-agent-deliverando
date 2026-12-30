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

### Shipment reports from the database (optional)

With `CHAT_DB_HOST`, `CHAT_DB_PORT` (default 3306), `CHAT_DB_NAME`,
`CHAT_DB_USER` and `CHAT_DB_PASSWORD` set, and `DELIVERANDO_SHIPPERS_PATH`
configured, the chat can also answer from MariaDB: shipment counts by status and
date, failed deliveries by reason, and the delivery attempts and trips of a
shipment (`app/tools/report_tools.py`).

- The SQL is fixed; the model only chooses a report, dates or a shipment number.
- The database holds every company's data, so each query is limited to the
  shippers `DELIVERANDO_SHIPPERS_PATH` returns for the user's token. Shipments
  without a shipper (some Spot ones) are therefore left out.
- Report sessions are read-only, with 15 seconds per statement. The database
  user needs no more than `SELECT` for them; see below for the chat history.
- Days follow the database clock (UTC).

### Chat history

With the same `CHAT_DB_*` variables set, conversations are saved per user in
MariaDB, so they are there after logging in again or on another device.

- Two tables, created at startup when missing: `chatbot_conversations` and
  `chatbot_messages` (`app/services/chatbot_database.py`). Everything the chatbot
  stores has the `chatbot_` prefix. No other table is written or altered, and
  there is no foreign key to `users`.
- The database user needs `CREATE`, `REFERENCES`, `SELECT`, `INSERT`, `UPDATE`
  and `DELETE` on those two tables, and `SELECT` on `token`.
- The user is never taken from the request (`app/services/chatbot_users.py`):
  Deliverando must accept the access token, and its `token` table must list it
  as live, which gives the `user_id`. This is checked again after 5 minutes.
- The backend saves each message itself, also when the chat is closed before
  the answer arrives. If the database is down the chat still answers, unsaved.
- The assistant's memory belongs to the user too. After a restart the last 20
  messages of a reopened conversation are read back; an action that was waiting
  for confirmation has to be prepared again.
- Conversations are kept until the user deletes them. They can hold customer
  data (names, addresses, phones), so decide how long they should be kept.

| Endpoint | |
| --- | --- |
| `GET /api/chat/conversations` | The user's 200 most recent conversations |
| `GET /api/chat/conversations/{id}` | Its newest 200 messages |
| `DELETE /api/chat/conversations/{id}` | Delete one |
| `DELETE /api/chat/conversations` | Delete all |
| `PUT /api/chat/conversations/{id}/messages/{message_id}/feedback` | `{"feedback": "up"}`, `"down"` or `null` |

They answer 503 when the history is not configured or not reachable.

### Flexible questions

`analyze_shipments` and `find_shipments` (`app/tools/analysis_tools.py`) answer
other questions without giving the model SQL. It picks from fixed choices:

- measure: shipments, packages, percent delivered, average delivery hours,
  failed deliveries;
- group by (up to two): status, shipper, region, zone, shipment type, driver,
  failure reason, day, weekday, month; optionally against the previous period;
- filters: dates (at most 366 days), status, shipper, region, zone, driver,
  shipment type, overdue (delivery date passed and not finished).

Also by number of attempts and by source (API, file upload, manual), total
weight, first-attempt success, and the filters weight, attempts, source,
delivered far from the address, delivered without a photo, and packages scanned
but not delivered.

To support a new question, add a measure, group or filter to the tables there.

### Records the API does not return

`app/tools/operations_tools.py` adds three tools, limited to the user's shippers
like the other reports:

| Tool | Answers | Privilege needed |
| --- | --- | --- |
| `get_shipment_records` | Who received a shipment, photos, distance from the address; package scans; edits with old and new values | |
| `get_trip_report` | Trips: number, stops, distance, cost; by trip, driver, day, month, status, vehicle type | `view_tripsList` |
| `get_operations_report` | Driver scores; expiring licences and vehicle papers | `view_driverList` |
| | Rows refused in web app file uploads | `view_batch` |
| | Emails about shipments that could not be sent | |

- The privilege is the one of the web app page that shows the same data. It is
  read from the role of the token's user, and reused for 2 minutes. Without it
  the report is refused.
- Trip cost and distance leave out trips that also carry other companies'
  shipments, and say how many.
- Distance from the address is computed from the driver's position, since
  `DISTANCE_TO_DELIVERY` has been 0 since 2022. Offline deliveries have none.
- These tools are sent to the model only when a message hints at them
  (`app/agent/request_size.py`); otherwise it can open them with
  `open_more_reports`, which costs one more step.
- The database user also needs `SELECT` on `packages`, `delivery_images`,
  `shipments_rev`, `trips`, `trip_details`, `vehicle_driver`, `vehicle_details`,
  `notification_event`, `notification_event_log`, `shipment_batch`, `batch`,
  `role_page_privileges_2` and `page_privilege`.

The rules for creating shipments are most of a model request, so they are sent
only once a conversation needs them (`app/agent/request_size.py`).

### Quick answers

Common questions are answered without the language model
(`app/agent/quick_answers.py`), in English or Spanish: the status, details,
history, delivery attempts or trip of a shipment number, shipment counts and
failure reasons for a period, the latest shipments, and what the chat's date
picker sends. Every word has to be
recognised; any other message goes to the model. Database and API connections
are kept open between questions, and a user's shipper list is reused by the
reports for 2 minutes.

`app/agent/quick_reports.py` does the same for "compare this month with last
month", rankings ("which zone has the most failed deliveries", "best driver"),
lists by status and comuna ("overdue shipments in Providencia"), "why is
734407 late?" and the status of up to 5 shipments. The whole sentence has to
match a pattern.

Questions that do use the model are limited by the provider's quota as well as
its speed: a report question sends about 7,000 tokens, so on a Groq plan with
8,000 tokens per minute a second one waits for the quota to refill.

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
| `DELIVERANDO_SHIPMENT_TYPES_PATH` | Creation: enabled shipment types | `/api/shipment/enabled-shipment-types` |
| `DELIVERANDO_SHIPPERS_BY_TYPE_PATH` | Creation: shippers allowed for a type (`?shipmentTypeId=`) | `/api/shipper/shipper-info-by-type` |
| `DELIVERANDO_OPERATIONAL_PARAMS_PATH` | Creation: shipper's `MAX_NUMBER_OF_PACKAGES` (`?shipperId=`) | `/api/operational-params/list-by-hierarchy` |

The last three are optional. Without the first, all four shipment types are
offered with the web app's ids (Standard 1, Transfer 2, Spot 3, Reverse 4);
without the second, every shipper from `DELIVERANDO_SHIPPERS_PATH` is offered
for every type; without the third, the shipper's package limit is not checked.

Every write takes two steps (`app/tools/shipment_actions.py`): a `prepare_*`
tool checks the input against Deliverando, stores the exact request and returns
a summary with a confirmation id; `confirm_shipment_action` sends it. The server
refuses a confirmation made while answering the same user message that prepared
it, or from another conversation, so the user always sees the summary and has
to answer before anything changes. Pending actions expire after 15 minutes and
are kept in memory, so a restart discards them.

#### Speed of a status change

- The shipment, the status list and (when a reason is given) both reason
  lists are read at the same time, not one after another.
- The status, cancel-code and failed-delivery-code lists are kept in memory
  for 10 minutes, separately for each access token, so later changes reuse
  them. The shipment itself is always read fresh.
- The chat's Confirm button sends `"choice": "confirm"` with the message
  (`/api/chat` and `/api/chat/stream`). The backend then runs
  `confirm_shipment_action` at once for the action prepared in the previous
  reply and words the result in code, without the model; only a change that
  failed is explained by the model. All the usual checks
  still apply (same conversation, later message, action not expired, sent
  only once). If there is nothing to confirm, the message goes to the model
  as usual. `"choice": "cancel"` drops the prepared action, so it can no
  longer be confirmed.

- Plain changes are prepared without the model (`app/agent/quick_actions.py`):
  "change the status of 734407 to Delivered" (English or Spanish), the status
  picked after "which status?", what the chat's "Create shipment" form sends,
  and a bare "create a shipment". A typed "yes" or "cancel" right after the
  summary counts as the button. The same checks and the same confirmation
  apply. Anything not fully understood, invalid values and
  refused changes go to the model.
- For a failed or cancelled status the reason is asked first, with the valid
  reasons as buttons; "no reason" skips it, and a reason in the user's own
  words goes to the model. A file uploaded without a message is checked
  without the model too, unless none of its rows is ready.
- The form is read by its labels, which must match the web app's translations;
  `tests/test_quick_actions.py` compares them. A label that does not match
  only makes that request slower: the model reads it.

### Shipment types

Creation follows the web app's create page (`buildShipmentPayload` in
`shipment.component.ts`): the shipment type decides which fields are required
and how the request is built. The type defaults to Standard and is matched in
English or Spanish (`Estándar`, `Transferencia`, `Devolución`, ...).

| Type | From | To | Required besides order, package, number of packages, pick-up date |
| --- | --- | --- | --- |
| Standard | shipper | entered address | shipper; recipient name, last name, phone; state, zone, address |
| Transfer | shipper | another shipper | shipper; destination shipper |
| Spot | entered address | entered address | sender name, last name, phone; origin state, zone, address; recipient and address as Standard |
| Reverse | entered address | shipper | sender and origin as Spot; destination shipper |

- Shippers are those enabled for the type. Spot sends no `shipperId`; it is
  filed under the account of the first shipper enabled for Spot, as on the page.
- Transfer and Reverse take the recipient and delivery address from the
  destination shipper, which is already geocoded. Spot and Reverse send the
  sender and pick-up address as `originSender`, geocoded before saving.
- Only Standard may have a delivery window. The shipper's
  `MAX_NUMBER_OF_PACKAGES` applies to every type but Spot.

### Creating shipments from a spreadsheet

When creation is enabled, the chat also accepts an Excel (`.xlsx`) or CSV file
of shipments, one per row:

- `POST /api/chat/upload` (multipart: `file`, `conversation_id`, optional
  `message`; Bearer token as for `/api/chat`) reads the file and answers like a
  chat message. The rows stay on the server; the model only learns the file's
  name, row count and recognised columns, and works with the rows through the
  `prepare_shipments_from_upload` tool.
- Every row is checked exactly like a shipment typed into the chat (same
  validation and Deliverando look-ups, fetched once per file). The summary
  lists the ready rows and, for each other row, why it cannot be created.
  Values the user then gives in the chat fill empty cells (or, when asked,
  replace the file's values), so a one-row file works as a pre-filled form.
- One confirmation creates all ready rows and the answer reports each created
  shipment number and each failed row with its reason. Four are saved at a
  time; addresses are checked ahead of the saves (eight at a time, a repeated
  address once), and the new numbers are read with one list request.
- `GET /api/chat/shipment-template` downloads a blank template with an
  Instructions sheet. Headers are matched in English or Spanish, ignoring case
  and accents (e.g. `Comuna`, `Teléfono`, `N° Orden`), so other exports usually
  work as they are.
- A `Shipment type` column lets one file mix types; each row is checked for
  its own type, and columns a type does not use are left empty (the
  template's Instructions sheet says which type needs which column).

Limits: 2 MB, 100 shipments per file, first worksheet only; old `.xls` files
must be saved as `.xlsx`. Uploads are kept in memory for 30 minutes per
conversation. Refused files return 400 (413 when too large) with
`detail.code` (`unsupported`, `old_format`, `unreadable`, `no_header`,
`no_rows`, `too_many_rows`, `too_large`, `creation_disabled`, ...).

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

### Values in the user's own words

Users can give shipment details in any order and format, in one message or
several. `app/tools/natural_input.py` converts what they write before
validation, whether the model passed it on as written or converted it first:

- Dates: ISO, day-first (`24/12`, `24-12-26`), month names in English or
  Spanish (`24 Dec`, `24 de diciembre`), `today`/`hoy`, `tomorrow`/`mañana`,
  `pasado mañana`, `in 3 days`, weekdays (`friday`, `el lunes próximo`).
  Without a year, the next such date is used.
- Phones: spaces, dashes and brackets are dropped; a 9-digit number starting
  with 9 gets `+56`, a number with the country code but no `+` gets the `+`.
- Counts and weights in words (`two boxes`, `dos bultos`, `2,5 kg`, `500 g`);
  yes/no in either language for the notification flags.
- A full name (`recipient_name`, `sender_name`, or both names in the first
  name field) is split into first and last name; a window such as
  `10am to 3pm` or `entre 10 y 15` (`delivery_window`) into start and end.
- Shipment types by description (`a return`, `transfer between stores`).
- Shippers, regions, zones, package types, statuses and reasons also match
  with extra words (`Región Metropolitana`, `comuna de Providencia`) or a
  small typo (`Providenca`, `delivred`), as long as one option is clearly
  closest. A weight picks the package type whose name covers it (`3 kg`
  matches `Small (0-4 kg)`). The summary to confirm shows what was matched.

### Options to pick from

When the assistant needs a value that must come from a list, the response
carries the valid options, so the web app can show them as buttons:

```json
{"conversation_id": "...", "answer": "Which zone?", "requires_confirmation": false,
 "suggestions": {"field": "zone",
                 "options": [{"value": "Las Condes", "label": "Las Condes"}, ...]}}
```

- Options come from a value that did not match (closest spellings first, or
  only the candidates when several matched), or from the `get_field_options`
  tool, which the model calls before asking for a value the user has not
  given (shipment type, shipper, region, zone, package type, number of
  packages, window hours, status, reason).
- A request to create a shipment that names no type ("create a shipment",
  "nuevo envío") is recognised in code (`app/agent/intents.py`): the
  account's enabled types are offered as buttons and the model is told to ask
  for the type first, since it decides which details are needed. This does
  not depend on the model calling a tool. Messages that mention a type or a
  shipment number (`new status for 734407`) are left alone.
- `suggestions` is left out when there are none, and while an action awaits
  confirmation. Only the latest answer's options count; a later successful
  prepare in the same turn withdraws them.
- Picking an option sends its `value` as an ordinary chat message. Up to 300
  options are sent so the web app can filter them as the user types.

### Shipment data as cards and tables

Answers carry a `display` list (left out when empty) with the shipment data
the reply is based on, built in code from the tools' results
(`app/agent/display.py`), so what the user sees is exactly what Deliverando
returned. Each block has a `kind`:

- `shipment`: one shipment (`shipment_id`, `status`, `fields`), from the
  status or details tools;
- `shipments`: a list as a table (`columns`, `rows`, `total`);
- `history`: the status changes as a timeline (`events`);
- `review`: a prepared change to confirm (`action`, `fields`, and for a file
  `rows` and `problems`);
- `result`: what a confirmed change did (`ok`, `fields`, `rows`, `problems`);
- `page`: a link to the web app page with more, for answers given as text
  (`page`: `shipment`, `trips`, `drivers` or `uploads`; `shipment_id`). It is
  left out when a card of the same shipment is shown, which has the link too.
  A web app older than this kind cannot show it, so deploy the web app first.

Field keys are fixed names (`customerOrder`, `zone`, `newStatus`...) that the
web app translates. Since the data is shown, the model is told to keep its
own text to one or two sentences.

### Live status while the assistant works

`POST /api/chat/stream` (JSON body as above) and `POST /api/chat/upload/stream`
(form fields as `/api/chat/upload`) answer the same way but report each step
as it happens. The response is `application/x-ndjson`, one JSON object per line:

```text
{"type": "status", "step": "understanding"}
{"type": "status", "step": "fetching_details"}
{"type": "status", "step": "creating_shipments", "done": 12, "total": 40}
{"type": "status", "step": "preparing_answer"}
{"type": "answer", "conversation_id": "...", "answer": "...", "requires_confirmation": false}
```

The last line is either `answer` or `{"type": "error", "message": "..."}`.
Steps come from the tools the agent actually calls (`app/agent/progress.py`
maps tool names to steps); bulk creation adds one counted line per shipment.
The web app translates the step codes. Auth failures and unusable files are
still refused with a plain 4xx before anything is streamed.

Closing the chat mid-answer does not stop the run: a confirmed action always
finishes, only its remaining status lines are dropped. Reverse proxies must
not buffer these responses (the reply sets `X-Accel-Buffering: no` for nginx).

## Tests

```powershell
python -m pytest
```

Tests use mocked HTTP transports and do not require live Deliverando or Claude
credentials. The assistant's working memory and prepared actions are kept in
the process, so with several workers a user must stay on the same one.

## Request flow and file responsibilities

1. `app/main.py` validates settings at startup, configures CORS, and manages the
   shared HTTP client and agent lifecycle.
2. `app/api/chat.py` validates the request and checks the bearer token against
   the configured Deliverando authentication-validation GET endpoint.
3. `app/agent/graph.py` invokes the LangGraph agent. Conversation IDs are
   combined with the user (or, when unknown, the token) in a one-way hash, so
   different users cannot share memory. `app/api/chat_turn.py` saves the turn.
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
