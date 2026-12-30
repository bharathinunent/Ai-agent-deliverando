"""Answer common shipment questions at once, without the language model.

A model answer takes two calls to the provider, which is most of the waiting
time. Plain questions ("status of 734407", "how many shipments this week")
are recognised here, read with the same tools, and worded from templates.

Recognition is strict on purpose: every word of the message has to be known.
"mark 734407 as delivered" or "is 734407 late because of rain?" contain other
words, so they go to the model as before. Nothing here can change data.
"""

from dataclasses import dataclass
from datetime import date
import re
from typing import Any, Literal

from app.agent.context import AgentRuntimeContext
from app.agent.intents import _words
from app.agent.progress import TOOL_STEPS, Step
from app.tools.report_tools import DateRangeInput, ReportTools, StatusCountsInput, _answer
from app.tools.shipment_tools import ShipmentListInput, ShipmentTools, _shown

Language = Literal["en", "es"]

_SHIPMENT_NUMBER = re.compile(r"\d{5,9}")
_ENGLISH = set(
    "the a an of for is are was were what whats s show me give get tell can could "
    "you i want to know see check please my our shipment shipments number its "
    "current about on in has been do did does there have we how hi hello "
    "which who where many".split()
)
_SPANISH = set(
    "el la los las de del para es esta estan cual cuales que muestrame muestra dame "
    "ver quiero saber puedes por favor mi mis envio envios numero actual hola en un "
    "una se quien donde cuantos cuantas hay fueron hubo tiene al".split()
)

# Words that name what is asked about one shipment -> the tool that reads it.
_ONE_SHIPMENT = {
    "get_shipment_status": {"status", "where", "estado", "donde"},
    "get_shipment_details": {
        "details", "detail", "info", "information", "detalle", "detalles", "informacion"},
    "get_shipment_tracking_history": {
        "history", "track", "tracking", "historial", "seguimiento"},
    "get_delivery_attempts": {"attempt", "attempts", "intento", "intentos"},
    "get_shipment_trip": {
        "trip", "trips", "driver", "vehicle", "viaje", "viajes", "conductor",
        "chofer", "vehiculo"},
}
_DELIVERY_WORDS = {"delivery", "deliveries", "entrega", "entregas"}
_SPANISH_ONLY = {
    "estado", "donde", "detalle", "detalles", "informacion", "historial",
    "seguimiento", "intento", "intentos", "viaje", "viajes", "conductor", "chofer",
    "vehiculo", "entrega", "entregas",
}
_REPORT_TOOLS = {
    "get_delivery_attempts", "get_shipment_trip",
    "get_shipment_status_counts", "get_failed_delivery_reasons",
}

_PERIODS = (
    ("today", "today", "hoy"),
    ("yesterday", "yesterday", "ayer"),
    ("this_week", "this week", "esta semana"),
    ("last_month", "last month", "el mes pasado|mes pasado"),
    ("this_month", "this month", "este mes"),
    ("this_year", "this year", "este ano"),
    ("last_7_days", "(?:in )?(?:the )?last 7 days", "(?:en )?(?:los )?ultimos 7 dias"),
    ("last_30_days", "(?:in )?(?:the )?last 30 days", "(?:en )?(?:los )?ultimos 30 dias"),
)
_COUNT = ({"many"}, {"cuantos", "cuantas"})
_CREATED = {"created", "creados", "creado", "crearon"}
_DELIVERED = {"delivered", "entregados", "entregado", "entregaron"}
_FAILED = {"failed", "fail", "fallaron", "fallidos", "fallidas", "fallo"}
_WHY = {"why", "reason", "reasons", "motivo", "motivos", "razon", "razones"}
_LATEST = {"latest", "recent", "newest", "last", "ultimos", "recientes"}


# What the web app's date picker sends (its DATES_MESSAGE), in both languages.
_DAY = r"(\d{4}-\d{2}-\d{2})"
_CREATED_BETWEEN: tuple[tuple[Language, re.Pattern[str]], ...] = (
    ("en", re.compile(rf"Show the shipments created from {_DAY} to {_DAY}")),
    ("es", re.compile(rf"Muestra los envíos creados desde el {_DAY} hasta el {_DAY}")),
)


@dataclass(frozen=True)
class QuickQuestion:
    tool: str
    args: dict[str, Any]
    language: Language
    status: str | None = None  # the one status a count was asked for

    @property
    def step(self) -> Step:
        return TOOL_STEPS[self.tool]


def recognise(message: str, *, reports_enabled: bool) -> QuickQuestion | None:
    """The plain question in `message`, or None to leave it to the model."""
    question = _created_between(message) or _recognise(_words(message))
    if question is not None and question.tool in _REPORT_TOOLS and not reports_enabled:
        return None
    return question


def _created_between(message: str) -> QuickQuestion | None:
    for language, pattern in _CREATED_BETWEEN:
        found = pattern.fullmatch(message.strip())
        if found is None:
            continue
        try:
            start, end = (date.fromisoformat(day) for day in found.groups())
        except ValueError:
            return None
        if start > end:
            return None
        return QuickQuestion(
            "get_shipment_list",
            {"created_from": start.isoformat(), "created_to": end.isoformat()},
            language,
        )
    return None


def _recognise(words: list[str]) -> QuickQuestion | None:
    numbers = [w for w in words if _SHIPMENT_NUMBER.fullmatch(w)]
    if len(numbers) == 1:
        rest = {w for w in words if w != numbers[0]}
        return _about_one_shipment(numbers[0], rest)
    return None if numbers else _about_many(" ".join(words))


def _about_one_shipment(number: str, words: set[str]) -> QuickQuestion | None:
    tools = [tool for tool, names in _ONE_SHIPMENT.items() if words & names]
    # "where is the driver": the other word says more than "where" does.
    if len(tools) == 2 and words & {"where", "donde"} and not words & {"status", "estado"}:
        tools.remove("get_shipment_status")
    if len(tools) != 1:
        return None
    known = _ENGLISH | _SPANISH | _ONE_SHIPMENT[tools[0]] | {"where", "donde"}
    if tools[0] in {"get_shipment_status", "get_delivery_attempts"}:
        known |= _DELIVERY_WORDS
    if words - known:
        return None
    return QuickQuestion(tools[0], {"shipment_id": number}, _language(words))


def _about_many(text: str) -> QuickQuestion | None:
    period = None
    spanish_period = False
    for name, english, spanish in _PERIODS:
        for pattern, is_spanish in ((english, False), (spanish, True)):
            text, found = re.subn(rf"\b(?:{pattern})\b", " ", text)
            if found:
                if period is not None:
                    return None
                period, spanish_period = name, is_spanish
    words = set(text.split())
    language: Language = "es" if spanish_period else _language(words)
    filler = _ENGLISH | _SPANISH | _DELIVERY_WORDS

    if words & _WHY and words & _FAILED | words & {"failure", "failures", "fallas"}:
        extra = {"failure", "failures", "fallas"}
        if words - filler - _WHY - _FAILED - extra:
            return None
        return QuickQuestion("get_failed_delivery_reasons", {"period": period}, language)

    if words & (_COUNT[0] | _COUNT[1]):
        asked = [group for group in (_CREATED, _DELIVERED, _FAILED) if words & group]
        about_shipments = words & ({"shipment", "shipments", "envio", "envios"} | _DELIVERY_WORDS)
        if len(asked) > 1 or not about_shipments:
            return None
        if words - filler - (asked[0] if asked else set()):
            return None
        status = (
            "Delivered" if asked == [_DELIVERED]
            else "Failed Delivery" if asked == [_FAILED]
            else None
        )
        return QuickQuestion(
            "get_shipment_status_counts",
            {"period": period, "date_field": "delivery" if status else "created"},
            language,
            status,
        )

    if period is None and words & _LATEST and words & {"shipments", "envios"}:
        counts = [w for w in words if w.isdecimal()]
        if words - filler - _LATEST - set(counts) or len(counts) > 1:
            return None
        limit = int(counts[0]) if counts else 10
        if 1 <= limit <= 50:
            return QuickQuestion("get_latest_shipments", {"limit": limit}, language)
    return None


def _language(words: set[str]) -> Language:
    spanish = _SPANISH | _SPANISH_ONLY | _COUNT[1] | {
        "creados", "creado", "crearon", "entregados", "entregado", "entregaron",
        "fallaron", "fallidos", "fallidas", "fallo", "fallas", "motivo", "motivos",
        "razon", "razones", "ultimos", "recientes",
    }
    return "es" if len(words & spanish) > len(words & _ENGLISH) else "en"


class QuickAnswers:
    def __init__(self, shipments: ShipmentTools, reports: ReportTools | None) -> None:
        self._shipments = shipments
        self._reports = reports

    async def read(
        self, question: QuickQuestion, context: AgentRuntimeContext
    ) -> dict[str, Any]:
        """Run the question's tool; its card or table is shown as usual."""
        args = question.args
        if question.tool == "get_latest_shipments":
            result = await self._shipments.get_latest_shipments(args["limit"], context)
        elif question.tool == "get_shipment_list":
            result = await self._shipments.get_shipment_list(
                ShipmentListInput(**args), context
            )
        elif question.tool in _REPORT_TOOLS:
            assert self._reports is not None  # recognise() checked it
            if question.tool == "get_shipment_status_counts":
                report = self._reports.status_counts(StatusCountsInput(**args), context)
            elif question.tool == "get_failed_delivery_reasons":
                report = self._reports.failure_reasons(DateRangeInput(**args), context)
            elif question.tool == "get_delivery_attempts":
                report = self._reports.delivery_attempts(args["shipment_id"], context)
            else:
                report = self._reports.trip_info(args["shipment_id"], context)
            result = await _answer(report)
        else:
            read = getattr(self._shipments, question.tool)
            result = await read(args["shipment_id"], context)
        return _shown(question.tool, result, context)


def word(question: QuickQuestion, result: dict[str, Any]) -> str:
    """The reply text for a result, in the language of the question."""
    es = question.language == "es"
    number = question.args.get("shipment_id")
    if not result.get("ok"):
        return unread_text(number, result, es)
    data = result["data"]
    return _WORDING[question.tool](question, data, es)


def unread_text(number: str | None, result: dict[str, Any], es: bool) -> str:
    """What to say when a tool could not read what was asked."""
    if number and str(result.get("error", "")).endswith("was not found."):
        return (
            f"No se encontró el envío {number}. Revisa el número, por favor." if es
            else f"Shipment {number} was not found. Please double-check the number."
        )
    return (
        "No se pudo obtener la información en este momento. Inténtalo de nuevo." if es
        else "The information could not be retrieved right now. Please try again."
    )


def _status_name(item: dict[str, Any], es: bool) -> str:
    unknown = "sin estado" if es else "unknown"
    return (es and item.get("statusEs")) or item.get("status") or unknown


def _status_text(question: QuickQuestion, data: dict[str, Any], es: bool) -> str:
    number = question.args["shipment_id"]
    status = data.get("statuslabel") or data.get("statusEn")
    if not status:
        return f"Estos son los datos del envío {number}." if es else (
            f"Here is what is recorded for shipment {number}.")
    text = f"El envío {number} está en estado: {status}." if es else (
        f"Shipment {number} is: {status}.")
    reason = data.get("failedCodeDescription") or data.get("failedDescription")
    if reason:
        text += f" Motivo de la falla: {reason}." if es else f" Failure reason: {reason}."
    return text


def _history_text(question: QuickQuestion, data: dict[str, Any], es: bool) -> str:
    number, count = question.args["shipment_id"], len(data["events"])
    if not count:
        return f"El envío {number} no tiene historial." if es else (
            f"No history was found for shipment {number}.")
    return f"Historial del envío {number} ({count} registros):" if es else (
        f"History of shipment {number} ({count} entries):")


def _latest_text(question: QuickQuestion, data: dict[str, Any], es: bool) -> str:
    count = data["returned"]
    if not count:
        return "No se encontraron envíos." if es else "No matching shipments were found."
    return f"Últimos {count} envíos:" if es else f"The latest {count} shipments:"


def _created_between_text(question: QuickQuestion, data: dict[str, Any], es: bool) -> str:
    dates = _dates(
        {"from": question.args["created_from"], "to": question.args["created_to"]}, es
    )
    total, returned = data["totalCount"], data["returned"]
    if not returned:
        return f"No hay envíos creados {dates}." if es else (
            f"No shipments were created {dates}.")
    text = f"{total} envíos creados {dates}" if es else f"{total} shipments created {dates}"
    if isinstance(total, int) and total > returned:
        text += f"; aquí se muestran {returned}" if es else f"; showing {returned}"
    return text + ":"


def _attempts_text(question: QuickQuestion, data: dict[str, Any], es: bool) -> str:
    number, attempts = question.args["shipment_id"], data["attempts"]
    state = _status_name(data, es)
    if not attempts:
        return f"El envío {number} ({state}) no tiene intentos de entrega." if es else (
            f"Shipment {number} ({state}) has no delivery attempts recorded.")
    lines = [f"Intentos de entrega del envío {number} ({state}):" if es
             else f"Delivery attempts of shipment {number} ({state}):"]
    for item in attempts:
        parts = [str(item.get("deliveryDate", "")), _status_name(item, es),
                 str(item.get("failedReason") or item.get("failedNote") or "")]
        lines.append(f"{item.get('attempt', '-')}. " + ", ".join(p for p in parts if p))
    return "\n".join(lines)


def _trip_text(question: QuickQuestion, data: dict[str, Any], es: bool) -> str:
    number, trips = question.args["shipment_id"], data["trips"]
    if not trips:
        return f"El envío {number} no está asignado a un viaje." if es else (
            f"Shipment {number} is not assigned to a trip.")
    labels = (
        ("tripStatus", "Status", "Estado"), ("driver", "Driver", "Conductor"),
        ("driverCompany", "Carrier", "Transportista"),
        ("vehicleType", "Vehicle", "Vehículo"),
        ("pickupDate", "Pick-up date", "Fecha de retiro"),
        ("startTime", "Start", "Inicio"), ("endTime", "End", "Fin"),
        ("stopNumber", "Stop", "Parada"),
        ("plannedArrival", "Planned arrival", "Llegada planificada"),
    )
    trip = trips[0]  # the current trip, or else the newest
    trip_id = trip["tripId"]
    if trip["isCurrentTrip"]:
        head = f"El envío {number} va en el viaje {trip_id}." if es else (
            f"Shipment {number} is on trip {trip_id}.")
    else:
        head = f"Último viaje del envío {number}: {trip_id}." if es else (
            f"The last trip of shipment {number} was {trip_id}.")
    lines = [head] + [
        f"{spanish if es else english}: {trip[key]}"
        for key, english, spanish in labels if key in trip
    ]
    if len(trips) > 1:
        ids = ", ".join(str(t["tripId"]) for t in trips[1:])
        lines.append(f"Otros viajes: {ids}" if es else f"Other trips: {ids}")
    return "\n".join(lines)


def _dates(data: dict[str, Any], es: bool) -> str:
    if data["from"] == data["to"]:
        return f"el {data['from']}" if es else f"on {data['from']}"
    return f"del {data['from']} al {data['to']}" if es else f"from {data['from']} to {data['to']}"


_STATUS_ES = {"Delivered": "Entregado", "Failed Delivery": "Entrega Fallida"}


def _counts_text(question: QuickQuestion, data: dict[str, Any], es: bool) -> str:
    dates = _dates(data, es)
    if question.status:
        entry = next((s for s in data["statuses"] if s["status"] == question.status), None)
        count = entry["count"] if entry else 0
        name = _STATUS_ES[question.status] if es else question.status
        return (
            f"{count} envíos en estado {name}, con fecha de entrega {dates}." if es
            else f"{count} shipments are {name}, with a delivery date {dates}."
        )
    head = f"{data['total']} envíos creados {dates}" if es else (
        f"{data['total']} shipments created {dates}")
    if not data["statuses"]:
        return head + "."
    return "\n".join([
        head + (", por estado actual:" if es else ", by current status:"),
        *(f"{_status_name(s, es)}: {s['count']}" for s in data["statuses"]),
    ])


def _reasons_text(question: QuickQuestion, data: dict[str, Any], es: bool) -> str:
    dates = _dates(data, es)
    head = f"{data['totalFailures']} entregas fallidas {dates}" if es else (
        f"{data['totalFailures']} failed deliveries {dates}")
    if not data["reasons"]:
        return head + "."
    lines = [head + ":"]
    for item in data["reasons"]:
        reason = (es and item.get("reasonEs")) or item["reason"]
        if es and reason == "No reason recorded":
            reason = "Sin motivo registrado"
        lines.append(f"{reason}: {item['failures']}")
    return "\n".join(lines)


_WORDING = {
    "get_shipment_status": _status_text,
    "get_shipment_details": _status_text,
    "get_shipment_tracking_history": _history_text,
    "get_latest_shipments": _latest_text,
    "get_shipment_list": _created_between_text,
    "get_delivery_attempts": _attempts_text,
    "get_shipment_trip": _trip_text,
    "get_shipment_status_counts": _counts_text,
    "get_failed_delivery_reasons": _reasons_text,
}
