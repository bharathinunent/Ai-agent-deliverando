"""Read shipments from an uploaded Excel (.xlsx) or CSV file.

Each data row becomes a dict keyed by `CreateShipmentInput` field names, so the
rows go through exactly the same validation and Deliverando look-ups as a
shipment typed into the chat. Column headers are matched in English or Spanish,
ignoring case, accents and punctuation, so files exported from other tools
usually work without renaming columns.

Uploaded files are untrusted: size, rows and columns are capped, only the first
worksheet is read, formulas are read as their cached values and never run.
"""

import csv
from dataclasses import dataclass
from datetime import date, datetime, time
import io
import re
from typing import Any
import unicodedata

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_ROWS = 100
MAX_COLUMNS = 40
# Rows scanned in total, so a sheet formatted down to row 1,000,000 cannot
# keep the reader busy on blank rows.
MAX_SCANNED_ROWS = 5000
HEADER_SEARCH_ROWS = 10
MAX_HEADER_LENGTH = 60

XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


class SheetError(ValueError):
    """The file cannot be used; `code` lets the client show a translated message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


ALL = "All"
# Which shipment types need a column; mirrors the web app's create form.
STANDARD_TRANSFER = "Standard, Transfer"
STANDARD_SPOT = "Standard, Spot"
TRANSFER_REVERSE = "Transfer, Reverse"
SPOT_REVERSE = "Spot, Reverse"


@dataclass(frozen=True)
class ColumnSpec:
    field: str
    header: str
    required: str
    """"All", the shipment types that need the column, or "" when optional."""
    help: str
    aliases: tuple[str, ...]


# Template header first, then the other names a column may go by.
COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("shipment_type", "Shipment type", "",
               "Standard (default), Transfer, Spot or Reverse",
               ("type", "service", "tipo de envio", "tipo envio", "servicio",
                "tipo de despacho", "tipo despacho")),
    ColumnSpec("shipper", "Shipper", STANDARD_TRANSFER,
               "Origin shipper: name, company short name or id",
               ("shipper name", "origin shipper", "sender", "remitente", "embarcador",
                "tienda", "seller", "shipper origen", "tienda origen")),
    ColumnSpec("destination_shipper", "Destination shipper", TRANSFER_REVERSE,
               "Shipper receiving the shipment: name, company short name or id",
               ("shipper destino", "tienda destino", "remitente destino",
                "destination store", "shipper de destino")),
    ColumnSpec("customer_order", "Customer order", ALL, "Your order number; must be unique",
               ("customer order number", "order", "order number", "order no", "order id",
                "orden", "orden cliente", "orden de compra", "n orden", "no orden",
                "nro orden", "numero de orden", "pedido", "customerorder")),
    ColumnSpec("sender_first_name", "Sender first name", SPOT_REVERSE,
               "Person handing over the shipment at the origin",
               ("nombre remitente", "sender name", "nombre de remitente")),
    ColumnSpec("sender_last_name", "Sender last name", SPOT_REVERSE, "",
               ("apellido remitente", "sender surname", "apellido de remitente")),
    ColumnSpec("sender_phone", "Sender phone", SPOT_REVERSE,
               "International format, e.g. +56912345678",
               ("telefono remitente", "celular remitente", "sender mobile")),
    ColumnSpec("sender_email", "Sender email", "", "",
               ("email remitente", "correo remitente", "sender mail")),
    ColumnSpec("sender_company", "Sender company", "", "",
               ("empresa remitente", "sender company name")),
    ColumnSpec("origin_state", "Origin state", SPOT_REVERSE, "Region of the pick-up address",
               ("origin region", "region origen", "estado origen", "region de origen")),
    ColumnSpec("origin_zone", "Origin zone", SPOT_REVERSE, "Comuna of the pick-up address",
               ("origin comuna", "comuna origen", "zona origen", "comuna de origen")),
    ColumnSpec("origin_address", "Origin address", SPOT_REVERSE, "Pick-up street and number",
               ("pickup address", "pick up address", "direccion origen",
                "direccion de origen", "direccion de retiro", "direccion retiro")),
    ColumnSpec("origin_address_line_2", "Origin address line 2", "", "Apartment, floor, etc.",
               ("depto origen", "departamento origen", "origin apartment")),
    ColumnSpec("origin_city", "Origin city", "", "", ("ciudad origen",)),
    ColumnSpec("origin_zip_code", "Origin zip code", "", "",
               ("codigo postal origen", "origin postal code")),
    ColumnSpec("origin_instructions", "Origin instructions", "", "Pick-up instructions",
               ("pickup instructions", "instrucciones origen", "instrucciones de retiro",
                "indicaciones origen")),
    ColumnSpec("recipient_first_name", "Recipient first name", STANDARD_SPOT,
               "For Transfer and Reverse the destination shipper's contact is used",
               ("first name", "nombre", "nombre destinatario", "recpname")),
    ColumnSpec("recipient_last_name", "Recipient last name", STANDARD_SPOT, "",
               ("last name", "surname", "apellido", "apellidos", "apellido destinatario",
                "recplastname")),
    ColumnSpec("recipient_name", "Recipient name", "",
               "Full name; used when first and last name columns are absent",
               ("recipient", "full name", "name", "destinatario", "nombre completo",
                "nombre y apellido")),
    ColumnSpec("recipient_phone", "Recipient phone", STANDARD_SPOT,
               "International format, e.g. +56912345678",
               ("phone", "telephone", "mobile", "cell phone", "telefono", "celular", "movil",
                "telefono destinatario", "recpnotificationphone")),
    ColumnSpec("recipient_email", "Recipient email", "", "",
               ("email", "e mail", "mail", "correo", "correo electronico", "email destinatario",
                "recpnotificationemail")),
    ColumnSpec("recipient_company", "Recipient company", "", "",
               ("company", "empresa", "empresa destinatario", "recpcompanyname")),
    ColumnSpec("state", "State", STANDARD_SPOT, "Destination region, e.g. Metropolitana",
               ("region", "estado", "destination state", "region destino")),
    ColumnSpec("zone", "Zone", STANDARD_SPOT, "Destination comuna, e.g. Providencia",
               ("comuna", "district", "municipality", "zona", "destination zone",
                "comuna destino")),
    ColumnSpec("address", "Address", STANDARD_SPOT, "Destination street and number",
               ("street", "street address", "delivery address", "direccion", "calle",
                "direccion de entrega", "destination address", "direccion destino")),
    ColumnSpec("address_line_2", "Address line 2", "", "Apartment, floor, etc.",
               ("apartment", "apt", "unit", "depto", "departamento", "dpto", "oficina",
                "block", "complemento", "addressadditionalline")),
    ColumnSpec("city", "City", "", "", ("ciudad",)),
    ColumnSpec("zip_code", "Zip code", "", "",
               ("zip", "postal code", "postcode", "codigo postal")),
    ColumnSpec("package_type", "Package type", ALL, "Weight band or weight, e.g. Between 0 and 4 kg or 3 kg",
               ("package", "package size", "tipo de paquete", "tipo paquete", "paquete",
                "tamano", "tamano paquete")),
    ColumnSpec("number_of_packages", "Number of packages", ALL, "1 to 6",
               ("packages", "quantity", "qty", "cantidad", "bultos", "cantidad de bultos",
                "n de bultos", "no de bultos", "numero de bultos", "numberofpackages")),
    ColumnSpec("custom_weight_kg", "Weight kg", "", "Only for the Custom package type",
               ("weight", "custom weight", "peso", "peso kg")),
    ColumnSpec("pickup_date", "Pick-up date", ALL, "Today or later, e.g. 2026-12-24",
               ("pickup date", "pickup", "date", "deliver date", "delivery date", "fecha",
                "fecha de retiro", "fecha retiro", "fecha de entrega", "fecha entrega")),
    ColumnSpec("delivery_start_time", "Delivery start time", "",
               "Standard only: 10:00 to 16:00",
               ("start time", "delivery start", "window start", "desde", "hora inicio",
                "hora desde")),
    ColumnSpec("delivery_end_time", "Delivery end time", "",
               "Standard only: 15:00 to 21:00, at least 5 hours after the start",
               ("end time", "delivery end", "window end", "hasta", "hora fin", "hora hasta")),
    ColumnSpec("customer_ref1", "Customer reference 1", "", "",
               ("reference 1", "ref 1", "customer ref 1", "referencia 1", "ref1")),
    ColumnSpec("customer_ref2", "Customer reference 2", "", "",
               ("reference 2", "ref 2", "customer ref 2", "referencia 2", "ref2")),
    ColumnSpec("delivery_instructions", "Delivery instructions", "", "",
               ("instructions", "notes", "comments", "instrucciones", "observaciones",
                "comentarios", "indicaciones")),
    ColumnSpec("notify_by_email", "Notify by email", "", "Yes or No",
               ("email notification", "notificar por email", "notificar email",
                "aviso email")),
    ColumnSpec("notify_by_phone", "Notify by phone", "", "Yes or No",
               ("phone notification", "sms", "notificar por telefono", "notificar telefono",
                "aviso telefono")),
)

_DATE_FIELDS = {"pickup_date"}
_TIME_FIELDS = {"delivery_start_time", "delivery_end_time"}
_BOOL_FIELDS = {"notify_by_email", "notify_by_phone"}
_NUMBER_FIELDS = {"number_of_packages", "custom_weight_kg"}
_PHONE_FIELDS = {"recipient_phone", "sender_phone"}
_TRUE = {"yes", "y", "si", "s", "true", "1", "x"}
_FALSE = {"no", "n", "false", "0"}
_DATE_FORMATS = ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y/%m/%d", "%d/%m/%y")


def _fold(text: str) -> str:
    """Lowercase, accent-free words: "Nº de Teléfono*" -> "no de telefono"."""
    decomposed = unicodedata.normalize("NFKD", text.strip().casefold())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", plain).strip()


_HEADER_INDEX: dict[str, str] = {}
for _spec in COLUMNS:
    for _name in (_spec.field.replace("_", " "), _spec.header, *_spec.aliases):
        _HEADER_INDEX.setdefault(_fold(_name), _spec.field)


@dataclass(frozen=True)
class SheetRow:
    number: int
    """The row number as shown in the spreadsheet, so users can find it."""
    values: dict[str, Any]


@dataclass(frozen=True)
class ShipmentSheet:
    file_name: str
    rows: tuple[SheetRow, ...]
    columns: tuple[str, ...]
    """Headers that were recognised."""
    ignored_columns: tuple[str, ...]


def read_shipment_sheet(file_name: str, content: bytes) -> ShipmentSheet:
    name = _safe_name(file_name)
    if len(content) > MAX_FILE_BYTES:
        raise SheetError("too_large", "The file is larger than 2 MB.")
    if not content:
        raise SheetError("empty", "The file is empty.")
    extension = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if extension == "xlsx":
        raw_rows = _xlsx_rows(content)
    elif extension == "csv":
        raw_rows = _csv_rows(content)
    elif extension == "xls":
        raise SheetError(
            "old_format",
            "Old .xls files are not supported. Save the file as .xlsx and upload it again.",
        )
    else:
        raise SheetError("unsupported", "Upload an Excel (.xlsx) or CSV file.")
    return _to_sheet(name, raw_rows)


def _safe_name(file_name: str) -> str:
    name = re.split(r"[\\/]", file_name or "")[-1]
    name = "".join(c for c in name if c.isprintable()).strip()
    return name[:100] or "upload"


def _xlsx_rows(content: bytes) -> list[tuple[int, list[Any]]]:
    # Imported here so the app starts even before openpyxl is installed;
    # only uploads need it.
    from openpyxl import load_workbook

    try:
        workbook = load_workbook(
            io.BytesIO(content), read_only=True, data_only=True, keep_links=False
        )
    # A damaged or disguised file can fail anywhere in the zip/XML parsing,
    # with many different exception types.
    except Exception as exc:
        raise SheetError("unreadable", "The file could not be read as an Excel workbook.") from exc
    try:
        if not workbook.worksheets:
            raise SheetError("no_rows", "The workbook has no sheets.")
        sheet = workbook.worksheets[0]
        rows: list[tuple[int, list[Any]]] = []
        for number, values in enumerate(
            sheet.iter_rows(max_col=MAX_COLUMNS, values_only=True), start=1
        ):
            if number > MAX_SCANNED_ROWS:
                break
            rows.append((number, list(values)))
        return rows
    finally:
        workbook.close()


def _csv_rows(content: bytes) -> list[tuple[int, list[Any]]]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Excel on Windows saves CSV in the local code page.
        text = content.decode("cp1252", errors="replace")
    sample = text[:4096]
    try:
        dialect: Any = csv.Sniffer().sniff(sample, delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    reader = csv.reader(io.StringIO(text), dialect)
    rows: list[tuple[int, list[Any]]] = []
    for number, values in enumerate(reader, start=1):
        if number > MAX_SCANNED_ROWS:
            break
        rows.append((number, values[:MAX_COLUMNS]))
    return rows


def _to_sheet(name: str, raw_rows: list[tuple[int, list[Any]]]) -> ShipmentSheet:
    header_at = None
    mapping: dict[int, str] = {}
    for index, (_, values) in enumerate(raw_rows[:HEADER_SEARCH_ROWS]):
        found = _map_headers(values)
        if len(found) >= 2:
            header_at, mapping = index, found
            break
    if header_at is None:
        raise SheetError(
            "no_header",
            "No column headers were recognised. Use the template's headers, "
            "e.g. Customer order, Recipient phone, Zone.",
        )

    header_values = raw_rows[header_at][1]
    columns = tuple(_header_text(header_values[i]) for i in sorted(mapping))
    ignored = tuple(
        _header_text(value)
        for i, value in enumerate(header_values)
        if i not in mapping and _header_text(value)
    )

    rows: list[SheetRow] = []
    for number, values in raw_rows[header_at + 1:]:
        row: dict[str, Any] = {}
        for i, field in mapping.items():
            if i < len(values):
                value = _cell(field, values[i])
                if value is not None:
                    row[field] = value
        if not row:
            continue
        if len(rows) == MAX_ROWS:
            raise SheetError(
                "too_many_rows",
                f"The file has more than {MAX_ROWS} shipments. Split it into smaller files.",
            )
        rows.append(SheetRow(number=number, values=_split_full_name(row)))
    if not rows:
        raise SheetError("no_rows", "The file has headers but no shipment rows.")
    return ShipmentSheet(file_name=name, rows=tuple(rows), columns=columns,
                         ignored_columns=ignored)


def _header_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()[:MAX_HEADER_LENGTH]


def _map_headers(values: list[Any]) -> dict[int, str]:
    mapping: dict[int, str] = {}
    used: set[str] = set()
    for i, value in enumerate(values):
        if not isinstance(value, str):
            continue
        field = _HEADER_INDEX.get(_fold(value))
        if field is not None and field not in used:
            mapping[i] = field
            used.add(field)
    return mapping


def _split_full_name(row: dict[str, Any]) -> dict[str, Any]:
    full = row.pop("recipient_name", None)
    if isinstance(full, str) and (
        "recipient_first_name" not in row or "recipient_last_name" not in row
    ):
        first, _, last = full.strip().partition(" ")
        row.setdefault("recipient_first_name", first)
        if last.strip():
            row.setdefault("recipient_last_name", last.strip())
    return row


def _cell(field: str, value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    if field in _DATE_FIELDS:
        return _to_date(value)
    if field in _TIME_FIELDS:
        return _to_time(value)
    if field in _BOOL_FIELDS:
        return _to_bool(value)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if field in _PHONE_FIELDS and isinstance(value, int):
        # Excel drops the leading "+" of a phone typed as a number; a number
        # this long can only be a full international one.
        digits = str(value)
        return f"+{digits}" if len(digits) >= 10 else digits
    if field in _NUMBER_FIELDS:
        return value
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    return str(value)


def _to_date(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        pass
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return text  # left for validation to report


def _to_time(value: Any) -> Any:
    if isinstance(value, datetime):
        value = value.time()
    if isinstance(value, time):
        return f"{value.hour}:{value.minute:02d}"
    if isinstance(value, float) and 0 <= value < 1:
        # A time typed into a General-formatted cell is a fraction of a day.
        minutes = round(value * 24 * 60)
        return f"{minutes // 60}:{minutes % 60:02d}"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def _to_bool(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    folded = _fold(str(value))
    if folded in _TRUE:
        return True
    if folded in _FALSE:
        return False
    return str(value)


def build_template() -> bytes:
    """An .xlsx with one header row to fill in, and a sheet explaining each column."""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Shipments"
    headers = [
        f"{spec.header} *" if spec.required == ALL else spec.header
        for spec in COLUMNS
        if spec.field != "recipient_name"
    ]
    sheet.append(headers)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for column in sheet.columns:
        sheet.column_dimensions[column[0].column_letter].width = max(
            14, len(str(column[0].value)) + 2
        )
    sheet.freeze_panes = "A2"

    guide = workbook.create_sheet("Instructions")
    guide.append(["Column", "Required for", "What to enter"])
    for cell in guide[1]:
        cell.font = Font(bold=True)
    for spec in COLUMNS:
        if spec.field != "recipient_name":
            guide.append([spec.header, spec.required or "Optional", spec.help])
    guide.append([])
    guide.append(["Fill one shipment per row on the Shipments sheet. "
                  f"Up to {MAX_ROWS} rows per file. Headers in Spanish also work."])
    guide.append(["Standard: origin shipper to an address you enter. Transfer: origin "
                  "shipper to a destination shipper. Spot: an origin address you enter "
                  "to an address you enter. Reverse: an origin address you enter back "
                  "to a destination shipper. Leave the columns a type does not use empty."])
    guide.column_dimensions["A"].width = 24
    guide.column_dimensions["B"].width = 20
    guide.column_dimensions["C"].width = 60

    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()
