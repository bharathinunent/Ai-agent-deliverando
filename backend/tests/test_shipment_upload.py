import asyncio
from datetime import date, datetime, time, timedelta
import io
import json
from typing import Any

from fastapi.testclient import TestClient
import httpx
from openpyxl import Workbook, load_workbook
import pytest

from app.agent.context import AgentRuntimeContext
from app.agent.pending_actions import PendingActionStore
from app.agent.uploads import UploadStore
from app.main import create_app
from app.services.deliverando_api import DeliverandoAPIService
from app.services.shipment_sheet import (
    MAX_FILE_BYTES,
    MAX_ROWS,
    SheetError,
    ShipmentSheet,
    build_template,
    read_shipment_sheet,
)
from app.tools.shipment_actions import ShipmentActionTools, UploadedShipmentsInput
from tests.test_shipment_actions import FakeDeliverando, make_settings

TOMORROW = date.today() + timedelta(days=1)
HEADERS = [
    "Shipper", "Customer order", "Recipient first name", "Recipient last name",
    "Recipient phone", "State", "Zone", "Address", "Package type",
    "Number of packages", "Pick-up date",
]


def xlsx(rows: list[list[Any]]) -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    for row in rows:
        sheet.append(row)
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def shipment_row(order: str, **changes: Any) -> list[Any]:
    values = {
        "Shipper": "Main Store", "Customer order": order,
        "Recipient first name": "Ana", "Recipient last name": "Rojas",
        "Recipient phone": "+56912345678", "State": "Metropolitana",
        "Zone": "Providencia", "Address": f"Av. Providencia {order}",
        "Package type": "Small", "Number of packages": 1, "Pick-up date": TOMORROW,
    }
    values.update(changes)
    return [values[h] for h in HEADERS]


# --------------------------------------------------------------------------- #
# Reading files
# --------------------------------------------------------------------------- #


def test_reads_spanish_headers_below_a_title_and_cleans_cells() -> None:
    content = xlsx([
        ["Carga de envíos - diciembre"],
        [],
        ["Remitente", "N° Orden", "Destinatario", "Teléfono", "Región", "Comuna",
         "Dirección", "Tipo de paquete", "Bultos", "Fecha de retiro", "Desde",
         "Notificar por email", "Color favorito"],
        ["Main Store", 1001, "Ana María Rojas", 56912345678.0, "Metropolitana",
         "Providencia", "Av. Providencia 1", "Small", 2.0,
         datetime.combine(TOMORROW, time()), time(10, 0), "Sí", "azul"],
        [None, None, None],
        ["Main Store", "1002", "Luis Soto", "+56 9 8765 4321", "Metropolitana",
         "Las Condes", "Apoquindo 2", "Small", 1, TOMORROW.strftime("%d/%m/%Y"),
         "10", "no", None],
    ])

    sheet = read_shipment_sheet("envios.xlsx", content)

    assert [r.number for r in sheet.rows] == [4, 6]
    assert sheet.ignored_columns == ("Color favorito",)
    first, second = (r.values for r in sheet.rows)
    assert first == {
        "shipper": "Main Store", "customer_order": "1001",
        "recipient_first_name": "Ana", "recipient_last_name": "María Rojas",
        "recipient_phone": "+56912345678", "state": "Metropolitana",
        "zone": "Providencia", "address": "Av. Providencia 1", "package_type": "Small",
        "number_of_packages": 2, "pickup_date": TOMORROW,
        "delivery_start_time": "10:00", "notify_by_email": True,
    }
    assert second["pickup_date"] == TOMORROW
    assert second["recipient_phone"] == "+56 9 8765 4321"
    assert second["notify_by_email"] is False


def test_reads_semicolon_csv_saved_by_excel() -> None:
    text = "Orden;Nombre;Apellido;Teléfono\n55;José;Peña;+56911112222\n"

    sheet = read_shipment_sheet("envios.csv", text.encode("cp1252"))

    assert sheet.rows[0].values == {
        "customer_order": "55", "recipient_first_name": "José",
        "recipient_last_name": "Peña", "recipient_phone": "+56911112222",
    }


@pytest.mark.parametrize(
    ("name", "content", "code"),
    [
        ("old.xls", b"\xd0\xcf\x11\xe0", "old_format"),
        ("notes.txt", b"hello", "unsupported"),
        ("broken.xlsx", b"not really a zip file", "unreadable"),
        ("empty.xlsx", b"", "empty"),
        ("big.csv", b"x" * (MAX_FILE_BYTES + 1), "too_large"),
        ("plain.csv", b"alpha,beta\n1,2\n", "no_header"),
        ("headers.csv", b"Orden,Comuna\n", "no_rows"),
    ],
    ids=lambda value: value if isinstance(value, str) else "content",
)
def test_unusable_files_are_refused_with_a_code(
    name: str, content: bytes, code: str
) -> None:
    with pytest.raises(SheetError) as raised:
        read_shipment_sheet(name, content)
    assert raised.value.code == code


def test_too_many_rows_are_refused() -> None:
    rows = [HEADERS] + [shipment_row(str(n)) for n in range(MAX_ROWS + 1)]
    with pytest.raises(SheetError) as raised:
        read_shipment_sheet("many.xlsx", xlsx(rows))
    assert raised.value.code == "too_many_rows"


def test_template_headers_are_all_understood() -> None:
    template = load_workbook(io.BytesIO(build_template()))
    headers = [c.value for c in template["Shipments"][1]]
    filled = Workbook()
    filled.active.append(headers)
    filled.active.append(["x"] * len(headers))
    buffer = io.BytesIO()
    filled.save(buffer)

    sheet = read_shipment_sheet("template.xlsx", buffer.getvalue())

    assert sheet.ignored_columns == ()
    assert len(sheet.columns) == len(headers)


# --------------------------------------------------------------------------- #
# Preparing and creating
# --------------------------------------------------------------------------- #


class Harness:
    def __init__(self, sheet: ShipmentSheet | None) -> None:
        self.fake = FakeDeliverando()
        self.api = DeliverandoAPIService(make_settings(), httpx.MockTransport(self.fake))
        self.store = PendingActionStore()
        self.uploads = UploadStore()
        if sheet is not None:
            self.uploads.put("thread-1", sheet)
        self.tools = ShipmentActionTools(self.api)

    def context(self, turn: str) -> AgentRuntimeContext:
        return AgentRuntimeContext(
            "user-token", self.api, thread_id="thread-1", turn_id=turn,
            pending_actions=self.store, uploads=self.uploads,
        )

    async def prepare(self, turn: str = "turn-1", **fields: Any) -> dict[str, Any]:
        return await self.tools.prepare_uploaded_shipments(
            UploadedShipmentsInput(**fields), self.context(turn)
        )

    def saved(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.fake.requests if r.url.path == "/save"]


def sheet_of(*rows: list[Any]) -> ShipmentSheet:
    return read_shipment_sheet("shipments.xlsx", xlsx([HEADERS, *rows]))


@pytest.mark.asyncio
async def test_bulk_prepares_ready_rows_and_explains_the_others() -> None:
    harness = Harness(sheet_of(
        shipment_row("A1"),
        shipment_row("A2", Zone="Atlantis"),
        shipment_row("A3", **{"Recipient phone": None}),
        shipment_row("A1"),
        shipment_row("A5", Zone="Las Condes"),
    ))
    await harness.api.open()
    try:
        prepared = await harness.prepare()
    finally:
        await harness.api.close()

    assert prepared["ok"] is True
    summary = prepared["summary"]
    assert (summary["rowsInFile"], summary["ready"], summary["withProblems"]) == (5, 2, 3)
    assert [s["customerOrder"] for s in summary["shipments"]] == ["A1", "A5"]
    problems = {p["row"]: p for p in summary["problems"]}
    assert "Unknown zone 'Atlantis'" in problems[3]["error"]
    assert "Providencia" in problems[3]["options"]
    assert problems[4]["error"] == "A Standard shipment needs: Recipient phone."
    assert problems[5]["error"] == "Customer order A1 repeats row 2."
    assert "note" in summary
    assert harness.saved() == []
    # Look-ups are fetched once for the whole file, not once per row.
    assert harness.fake.paths().count("/shippers") == 1
    assert harness.fake.paths().count("/package-type") == 1


@pytest.mark.asyncio
async def test_values_given_in_chat_complete_and_correct_a_one_row_file() -> None:
    harness = Harness(sheet_of(
        shipment_row("B1", **{"Recipient phone": None, "Zone": "Atlantis"})
    ))
    await harness.api.open()
    try:
        prepared = await harness.prepare(
            fill_missing={"recipient_phone": "+56955554444", "zone": "Las Condes"},
            override={"zone": "Providencia", "number_of_packages": 3},
        )
    finally:
        await harness.api.close()

    assert prepared["ok"] is True
    shipment = prepared["summary"]["shipment"]
    assert shipment["phone"] == "+56955554444"
    # fill_missing only fills empty cells; override replaces the file's value.
    assert shipment["zone"] == "Providencia"
    assert shipment["packages"] == "3 x Between 0 and 4 kg"


@pytest.mark.asyncio
async def test_confirming_creates_every_ready_row_once() -> None:
    harness = Harness(sheet_of(shipment_row("C1"), shipment_row("C2"), shipment_row("C3")))
    await harness.api.open()
    try:
        prepared = await harness.prepare()
        confirmation = prepared["confirmation_id"]
        too_soon = await harness.tools.confirm(confirmation, harness.context("turn-1"))
        done = await harness.tools.confirm(confirmation, harness.context("turn-2"))
        again = await harness.tools.confirm(confirmation, harness.context("turn-3"))
    finally:
        await harness.api.close()

    assert too_soon["ok"] is False
    assert done["ok"] is True
    assert done["data"]["created"] == 3 and done["data"]["failed"] == 0
    assert {s["customerOrder"] for s in done["data"]["createdShipments"]} == {"C1", "C2", "C3"}
    assert all(s["shipmentId"] == 900001 for s in done["data"]["createdShipments"])
    assert again["ok"] is False
    assert sorted(s["customerOrder"] for s in harness.saved()) == ["C1", "C2", "C3"]


@pytest.mark.asyncio
async def test_rows_deliverando_refuses_are_reported_per_row() -> None:
    harness = Harness(sheet_of(shipment_row("D1"), shipment_row("D2")))
    harness.fake.save_status = 400
    await harness.api.open()
    try:
        prepared = await harness.prepare()
        done = await harness.tools.confirm(
            prepared["confirmation_id"], harness.context("turn-2")
        )
    finally:
        await harness.api.close()

    assert done["ok"] is False
    assert done["created"] == 0 and done["failed"] == 2
    assert "Customer order already exists" in done["failedRows"][0]["error"]


@pytest.mark.asyncio
async def test_nothing_is_prepared_when_no_row_is_ready() -> None:
    harness = Harness(sheet_of(shipment_row("E1", Zone="Atlantis")))
    await harness.api.open()
    try:
        prepared = await harness.prepare()
    finally:
        await harness.api.close()

    assert prepared["ok"] is False
    assert prepared["problems"][0]["row"] == 2
    assert not harness.store.prepared_in_turn("thread-1", "turn-1")


@pytest.mark.asyncio
async def test_prepare_without_an_upload_asks_for_the_file() -> None:
    harness = Harness(None)
    await harness.api.open()
    try:
        prepared = await harness.prepare()
    finally:
        await harness.api.close()

    assert prepared["ok"] is False
    assert "attach the file again" in prepared["error"]


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #


def upload_app(**settings: Any) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(204)

    return create_app(
        make_settings(**settings), deliverando_transport=httpx.MockTransport(handler)
    )


def test_upload_reads_the_file_and_passes_it_to_the_agent() -> None:
    app = upload_app()
    seen: dict[str, Any] = {}
    with TestClient(app) as client:

        async def fake_invoke_with_upload(
            sheet: ShipmentSheet, message: str, conversation_id: str, access_token: str
        ) -> str:
            seen.update(sheet=sheet, message=message, conversation_id=conversation_id,
                        access_token=access_token)
            return "2 shipments are ready. Shall I create them?"

        app.state.agent.invoke_with_upload = fake_invoke_with_upload
        app.state.agent.awaits_confirmation = lambda *_: True
        response = client.post(
            "/api/chat/upload",
            headers={"Authorization": "Bearer test-token"},
            data={"conversation_id": "conversation-1", "message": "Use tomorrow"},
            files={"file": ("shipments.xlsx",
                            xlsx([HEADERS, shipment_row("F1"), shipment_row("F2")]))},
        )

    assert response.status_code == 200
    assert response.json() == {
        "conversation_id": "conversation-1",
        "answer": "2 shipments are ready. Shall I create them?",
        "requires_confirmation": True,
    }
    assert len(seen["sheet"].rows) == 2
    assert seen["message"] == "Use tomorrow"
    assert seen["access_token"] == "test-token"


@pytest.mark.parametrize(
    ("settings", "file", "status", "code"),
    [
        ({}, ("notes.txt", b"hi"), 400, "unsupported"),
        ({}, ("big.csv", b"x" * (MAX_FILE_BYTES + 10)), 413, "too_large"),
        ({"shipment_create_path": None}, ("a.csv", b"Orden,Comuna\n1,x\n"), 400,
         "creation_disabled"),
    ],
    ids=["unsupported", "too_large", "creation_disabled"],
)
def test_upload_refusals_carry_a_code(
    settings: dict[str, Any], file: tuple[str, bytes], status: int, code: str
) -> None:
    with TestClient(upload_app(**settings)) as client:
        response = client.post(
            "/api/chat/upload",
            headers={"Authorization": "Bearer test-token"},
            data={"conversation_id": "conversation-1"},
            files={"file": file},
        )
    assert response.status_code == status
    assert response.json()["detail"]["code"] == code


def test_upload_requires_bearer_token() -> None:
    with TestClient(upload_app()) as client:
        response = client.post(
            "/api/chat/upload",
            data={"conversation_id": "conversation-1"},
            files={"file": ("a.csv", b"Orden,Comuna\n1,x\n")},
        )
    assert response.status_code == 401


def test_template_downloads_as_xlsx() -> None:
    with TestClient(upload_app()) as client:
        response = client.get("/api/chat/shipment-template")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    assert "shipments-template.xlsx" in response.headers["content-disposition"]
    assert load_workbook(io.BytesIO(response.content)).sheetnames == [
        "Shipments", "Instructions",
    ]


class BusyDeliverando(FakeDeliverando):
    """Lists what was saved, and counts how many requests overlap."""

    def __init__(self, hidden: str | None = None) -> None:
        super().__init__()
        self.hidden = hidden  # an order missing from the list of the newest
        self.saved: list[str] = []
        self.running: dict[str, int] = {}
        self.most: dict[str, int] = {}

    async def answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.running[path] = self.running.get(path, 0) + 1
        self.most[path] = max(self.most.get(path, 0), self.running[path])
        await asyncio.sleep(0.002)
        self.running[path] -= 1
        response = self(request)
        body = json.loads(request.content) if request.method == "POST" else {}
        if path == "/save":
            self.saved.append(body["customerOrder"])
        if path == "/shipments":
            found = [
                {"shipmentId": 1000 + i, "customerOrder": order}
                for i, order in enumerate(self.saved)
                if order == body["order"] or (not body["order"] and order != self.hidden)
            ]
            return httpx.Response(200, json={"shipments": found[::-1][: body["maxResults"]]})
        return response


async def create_all(fake: BusyDeliverando, sheet: ShipmentSheet) -> dict[str, Any]:
    harness = Harness(sheet)
    harness.fake = fake
    harness.api = DeliverandoAPIService(make_settings(), httpx.MockTransport(fake.answer))
    harness.tools = ShipmentActionTools(harness.api)
    await harness.api.open()
    try:
        prepared = await harness.prepare()
        return await harness.tools.confirm(
            prepared["confirmation_id"], harness.context("turn-2"))
    finally:
        await harness.api.close()


@pytest.mark.asyncio
async def test_a_large_file_overlaps_reads_but_not_more_saves() -> None:
    fake = BusyDeliverando()
    rows = [shipment_row(f"L{i}", **{"Address": f"Av. Providencia {i}"}) for i in range(30)]
    done = await create_all(fake, sheet_of(*rows))

    assert done["data"]["created"] == 30
    assert sorted(fake.saved) == sorted(f"L{i}" for i in range(30))
    assert fake.most["/save"] == 4
    assert 4 < fake.most["/geocode"] <= 8
    assert fake.paths().count("/shipments") == 1
    # Each row reports the number of its own shipment.
    for entry in done["data"]["createdShipments"]:
        assert fake.saved[entry["shipmentId"] - 1000] == entry["customerOrder"]


@pytest.mark.asyncio
async def test_a_repeated_address_is_checked_once() -> None:
    fake = BusyDeliverando()
    done = await create_all(fake, sheet_of(
        *(shipment_row(f"R{i}", Address="Av. Providencia 1") for i in range(5))))
    assert done["data"]["created"] == 5
    assert fake.paths().count("/geocode") == 1


@pytest.mark.asyncio
async def test_a_number_missing_from_the_list_is_looked_up_alone() -> None:
    fake = BusyDeliverando(hidden="M1")
    done = await create_all(fake, sheet_of(*(shipment_row(f"M{i}") for i in range(3))))
    assert all("shipmentId" in entry for entry in done["data"]["createdShipments"])
    assert fake.paths().count("/shipments") == 2


@pytest.mark.asyncio
async def test_an_unverifiable_address_stops_only_its_rows() -> None:
    class OneBad(BusyDeliverando):
        async def answer(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/geocode" and b"Bad 1" in request.content:
                return httpx.Response(200, json={"status": "PARTIALLY_NORMALIZED"})
            if request.url.path == "/geocode" and b"Down 1" in request.content:
                return httpx.Response(500)
            return await super().answer(request)

    fake = OneBad()
    done = await create_all(fake, sheet_of(
        shipment_row("U1"), shipment_row("U2", Address="Bad 1"),
        shipment_row("U3", Address="Bad 1"), shipment_row("U4", Address="Down 1")))
    assert fake.saved == ["U1"]
    assert [f["row"] for f in done["data"]["failedRows"]] == [3, 4, 5]
