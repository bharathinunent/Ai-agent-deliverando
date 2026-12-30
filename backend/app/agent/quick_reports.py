"""Common questions about many shipments, answered without the language model.

The next step up from `quick_answers`: comparing two periods, ranking zones or
drivers, listing the shipments with a status, why one shipment is late, and
the status of several at once. The numbers come from the same limited tools.

A message has to match a whole sentence pattern. Whatever is left over, or a
place that is not exactly a comuna's name, sends it to the model instead, so a
condition the user gave is never dropped silently.
"""

import asyncio
from dataclasses import dataclass
import re
from typing import Any, Literal

from app.agent.context import AgentRuntimeContext
from app.agent.intents import _words
from app.agent.progress import Step
from app.agent.quick_answers import (
    _ENGLISH,
    _PERIODS,
    _SHIPMENT_NUMBER,
    _SPANISH,
    Language,
    QuickQuestion,
    _attempts_text,
    _dates,
    _status_text,
    unread_text,
)
from app.services.shipment_database import ShipmentDatabase
from app.tools.analysis_tools import AnalysisInput, AnalysisTools, FindInput
from app.tools.report_tools import ReportTools, _answer
from app.tools.shipment_tools import ShipmentTools, _shown

MAX_SHIPMENTS_AT_ONCE = 5
RANKED = 10

Kind = Literal["compare", "rank", "list", "why", "several"]
# A tool that was run: its name, arguments and result.
Call = tuple[str, dict[str, Any], dict[str, Any]]


@dataclass(frozen=True)
class ReportQuestion:
    kind: Kind
    language: Language
    args: dict[str, Any]
    zone: str | None = None
    what: tuple[str, str] = ("", "")  # what is counted, in English and Spanish

    @property
    def step(self) -> Step:
        return "fetching_details" if self.kind in {"why", "several"} else "searching_shipments"


# --------------------------------------------------------------------------- #
# Recognising
# --------------------------------------------------------------------------- #

_POLITE = re.compile(
    r"^(?:(?:please|can you|could you|hi|hello|show me|give me|tell me|por favor|hola|"
    r"puedes|dame) )+| (?:please|por favor)$"
)
_COMPARE: tuple[tuple[Language, re.Pattern[str]], ...] = (
    ("en", re.compile(
        r"(?:compare )?(?:the )?(?:shipments )?(?:of |for |from |in )?this (month|week|year)"
        r" (?:with|to|and|vs|versus|against) (?:the )?(?:last|previous) (month|week|year)")),
    ("es", re.compile(
        r"(?:compara(?:r)? )?(?:los )?(?:envios )?(?:de )?est[ea] (mes|semana|ano)"
        r" (?:con|y|vs|contra) (?:el |la )?(mes|semana|ano) (?:pasad[oa]|anterior)")),
)
_UNITS = {"mes": "month", "semana": "week", "ano": "year"}

_GROUPS = {
    "zone": ("zones?|comunas?", "zonas?|comunas?"),
    "region": ("regions?", "region(?:es)?"),
    "driver": ("drivers?", "conductor(?:es)?|chofer(?:es)?"),
    "shipper": ("shippers?", "shippers?"),
}
_FAILURES = {"measure": "failed_deliveries"}
_DELIVERED = {"status": ["delivered"], "date_field": "delivery"}
# How it is asked for (English, Spanish), the tool's choices, how it is worded.
_COUNTED: tuple[tuple[str, str, dict[str, Any], tuple[str, str]], ...] = (
    ("failed (?:deliveries|shipments)|failures", "(?:entregas|envios) fallid[ao]s|fallas",
     _FAILURES, ("Failed deliveries", "Entregas fallidas")),
    ("delivered shipments|deliveries", "envios entregados|entregas",
     _DELIVERED, ("Delivered shipments", "Envíos entregados")),
    ("shipments", "envios", {}, ("Shipments created", "Envíos creados")),
)
_BEST_DRIVER = (
    r"(?:who is |which is )?(?:the |our )?best driver",
    r"(?:quien es |cual es )?(?:el )?mejor (?:conductor|chofer)",
)

_BY_DELIVERY = {"date_field": "delivery"}
_LISTED: tuple[tuple[str, str, dict[str, Any], tuple[str, str]], ...] = (
    ("failed", "fallidos", {"status": ["failed"], **_BY_DELIVERY},
     ("failed shipments", "envíos fallidos")),
    ("delivered", "entregados", {"status": ["delivered"], **_BY_DELIVERY},
     ("delivered shipments", "envíos entregados")),
    ("overdue|late|delayed", "atrasados|retrasados|demorados",
     {"overdue": True, **_BY_DELIVERY},
     ("overdue shipments (not finished)", "envíos atrasados (sin finalizar)")),
    ("cancell?ed", "cancelados", {"status": ["cancelled"]},
     ("cancelled shipments", "envíos cancelados")),
    ("returned", "devueltos", {"status": ["returned"]},
     ("returned shipments", "envíos devueltos")),
    ("in transit", "en transito", {"status": ["in_transit"]},
     ("shipments in transit", "envíos en tránsito")),
    ("out for delivery", "en reparto", {"status": ["out_for_delivery"]},
     ("shipments out for delivery", "envíos en reparto")),
    ("on hold", "en espera", {"status": ["on_hold"]},
     ("shipments on hold", "envíos en espera")),
)

_WHY_ASKED = ({"why"}, {"por", "que"})
_LATE = {
    "late", "delayed", "failed", "fail", "overdue", "atrasado", "retrasado", "demorado",
    "fallo",
}
_STATUS_WORDS = {"status", "statuses", "where", "estado", "estados", "donde", "and", "y"}


def recognise_report(message: str) -> ReportQuestion | None:
    """The question `message` plainly asks, or None to leave it to the model."""
    words = _words(message)
    numbers = list(dict.fromkeys(w for w in words if _SHIPMENT_NUMBER.fullmatch(w)))
    if numbers:
        return _about_shipments(numbers, set(words) - set(numbers))
    text = _POLITE.sub("", " ".join(words))
    for language, pattern in _COMPARE:
        found = pattern.fullmatch(text)
        if found:
            now, before = (_UNITS.get(unit, unit) for unit in found.groups())
            if now != before:
                return None
            return ReportQuestion("compare", language, {"period": f"this_{now}"})
    period = None
    for name, english, spanish in _PERIODS:
        text, count = re.subn(rf"\b(?:{english}|{spanish})\b", " ", text)
        if count:
            if period is not None or count > 1:
                return None
            period = name
    text = _POLITE.sub("", " ".join(text.split()))
    return _ranking(text, period) or _listing(text, period)


def _about_shipments(numbers: list[str], words: set[str]) -> ReportQuestion | None:
    filler = _ENGLISH | _SPANISH
    if len(numbers) == 1:
        spanish = _WHY_ASKED[1] <= words
        if not (spanish or _WHY_ASKED[0] <= words) or not words & _LATE:
            return None
        if words - filler - _LATE - _WHY_ASKED[0] - _WHY_ASKED[1]:
            return None
        return ReportQuestion(
            "why", "es" if spanish else "en", {"shipment_id": numbers[0]})
    if len(numbers) > MAX_SHIPMENTS_AT_ONCE or words - filler - _STATUS_WORDS:
        return None
    if not words & {"status", "statuses", "where", "estado", "estados", "donde"}:
        return None
    language: Language = "es" if words & {"estado", "estados", "donde"} else "en"
    return ReportQuestion("several", language, {"shipment_ids": numbers})


def _ranking(text: str, period: str | None) -> ReportQuestion | None:
    languages: tuple[Language, ...] = ("en", "es")
    for i, language in enumerate(languages):
        if re.fullmatch(_BEST_DRIVER[i], text):
            return ReportQuestion(
                "rank", language,
                {**_DELIVERED, "group_by": ["driver"], "period": period},
                what=_COUNTED[1][3])
        for counted in _COUNTED:
            for group, names in _GROUPS.items():
                patterns = (
                    rf"(?:which|what) (?:{names[0]}) (?:has|have|had) (?:the )?most "
                    rf"(?:{counted[0]})|(?:top )?(?:{names[0]}) by (?:{counted[0]})"
                    rf"|(?:{counted[0]}) (?:by|per) (?:{names[0]})",
                    rf"(?:que|cual) (?:{names[1]}) (?:tiene|tienen|tuvo) mas "
                    rf"(?:{counted[1]})|(?:{counted[1]}) por (?:{names[1]})",
                )
                if re.fullmatch(patterns[i], text):
                    return ReportQuestion(
                        "rank", language,
                        {**counted[2], "group_by": [group], "period": period},
                        what=counted[3])
    return None


def _listing(text: str, period: str | None) -> ReportQuestion | None:
    for english, spanish, choices, what in _LISTED:
        patterns: tuple[tuple[Language, str], ...] = (
            ("en", r"(?:(?:show|list|find|get|which|what)(?: are)? )?(?:all )?(?:the |my |our )?"
                   rf"(?:(?:{english}) shipments|shipments (?:(?:that |which )?are )?"
                   rf"(?:{english}))(?: in (?P<zone>.+))?"),
            ("es", r"(?:(?:muestra|muestrame|lista|ver|que|cuales son) )?(?:todos )?"
                   rf"(?:los |mis )?envios (?:(?:que )?estan )?(?:{spanish})"
                   r"(?: en (?P<zone>.+))?"),
        )
        for language, pattern in patterns:
            found = re.fullmatch(pattern, text)
            if found:
                return ReportQuestion(
                    "list", language, {**choices, "period": period},
                    zone=found["zone"], what=what)
    return None


# --------------------------------------------------------------------------- #
# Answering
# --------------------------------------------------------------------------- #


class QuickReports:
    def __init__(
        self, shipments: ShipmentTools, reports: ReportTools, database: ShipmentDatabase
    ) -> None:
        self._shipments = shipments
        self._reports = reports
        self._analysis = AnalysisTools(reports, database)

    async def answer(
        self, question: ReportQuestion, context: AgentRuntimeContext
    ) -> tuple[str, list[Call]] | None:
        """The reply and the tools it used, or None to leave it to the model."""
        es = question.language == "es"
        if question.kind == "several":
            return await self._several(question, context)
        if question.kind == "why":
            number = question.args["shipment_id"]
            result = _shown(
                "get_delivery_attempts",
                await _answer(self._reports.delivery_attempts(number, context)),
                context,
            )
            text = _why_text(question, result["data"], es) if result["ok"] else (
                unread_text(number, result, es))
            return text, [("get_delivery_attempts", question.args, result)]
        if question.kind == "compare":
            return await self._compare(question, context)
        if question.kind == "rank":
            args = {**question.args, "order": "highest", "limit": RANKED}
            result = await _answer(self._analysis.analyze(AnalysisInput(**args), context))
            text = _rank_text(question, result["data"], es) if result["ok"] else (
                unread_text(None, result, es))
            return text, [("analyze_shipments", args, result)]

        args = dict(question.args)
        if question.zone is not None:
            zone = await self._analysis.zone_named(question.zone)
            if zone is None:
                return None  # a region, a typo or another condition
            args["zone"] = zone
        result = await _answer(self._analysis.find(FindInput(**args), context))
        text = _list_text(question, args.get("zone"), result["data"], es) if result["ok"] else (
            unread_text(None, result, es))
        return text, [("find_shipments", args, result)]

    async def _several(
        self, question: ReportQuestion, context: AgentRuntimeContext
    ) -> tuple[str, list[Call]]:
        numbers = question.args["shipment_ids"]
        results = await asyncio.gather(
            *(self._shipments.get_shipment_status(number, context) for number in numbers))
        lines, calls = [], []
        for number, result in zip(numbers, results, strict=True):
            es, args = question.language == "es", {"shipment_id": number}
            one = QuickQuestion("get_shipment_status", args, question.language)
            _shown(one.tool, result, context)
            lines.append(_status_text(one, result["data"], es) if result.get("ok")
                         else unread_text(number, result, es))
            calls.append((one.tool, args, result))
        return "\n".join(lines), calls

    async def _compare(
        self, question: ReportQuestion, context: AgentRuntimeContext
    ) -> tuple[str, list[Call]]:
        es = question.language == "es"
        asked = [
            {**question.args, "measure": measure, "compare_previous": True}
            for measure in ("shipments", "delivered_percent", "failed_deliveries")
        ]
        results = await asyncio.gather(
            *(_answer(self._analysis.analyze(AnalysisInput(**a), context)) for a in asked))
        calls = [("analyze_shipments", a, r) for a, r in zip(asked, results, strict=True)]
        failed = next((r for r in results if not r["ok"]), None)
        if failed is not None:
            return unread_text(None, failed, es), calls
        created, percent, failures = (r["data"] for r in results)
        now, before = (
            f"{d['from']} {'a' if es else 'to'} {d['to']}" for d in (created, created["previous"])
        )
        rows = (
            ("Envíos creados" if es else "Shipments created", created, ""),
            ("De ellos, entregados" if es else "Of those, delivered", percent, "%"),
            ("Entregas fallidas" if es else "Failed deliveries", failures, ""),
        )
        lines = [f"Comparación de {now} con {before}:" if es else f"Comparing {now} with {before}:"]
        for label, data, unit in rows:
            values = [
                "-" if value is None else f"{value}{unit}"
                for value in (data["total"], data["previous"]["total"])
            ]
            lines.append(f"{label}: {values[0]} ({'antes' if es else 'before'} {values[1]})")
        return "\n".join(lines), calls


def _why_text(question: ReportQuestion, data: dict[str, Any], es: bool) -> str:
    one = QuickQuestion("get_delivery_attempts", question.args, question.language)
    text = _attempts_text(one, data, es)
    if any(a.get("failedReason") or a.get("failedNote") for a in data["attempts"]):
        return text
    return text + (
        "\nNo hay un motivo de atraso registrado." if es
        else "\nNo reason for a delay is recorded."
    )


def _rank_text(question: ReportQuestion, data: dict[str, Any], es: bool) -> str:
    group = question.args["group_by"][0]
    name = {"zone": ("comuna", "comuna"), "region": ("region", "región"),
            "driver": ("driver", "conductor"), "shipper": ("shipper", "shipper")}[group][es]
    dates = _dates(data, es)
    if not data["rows"]:
        return f"{question.what[es]} {dates}: 0."
    head = f"{question.what[es]} {'por' if es else 'by'} {name}, {dates}"
    if data["moreRowsExist"]:
        head += f" (los {RANKED} primeros)" if es else f" (top {RANKED})"
    missing = "Sin registrar" if es else "Not recorded"
    return "\n".join([
        head + ":",
        *(f"{missing if row[group] == 'Not recorded' else row[group]}: {row['value']}"
          for row in data["rows"]),
        f"Total: {data['total']}",
    ])


def _list_text(
    question: ReportQuestion, zone: str | None, data: dict[str, Any], es: bool
) -> str:
    total, shown = data["totalCount"], data["shownToUser"]
    text = f"{total} {question.what[es]}"
    if zone:
        text += f" en {zone}" if es else f" in {zone}"
    if data["dateField"] == "delivery":
        text += ", con fecha de entrega" if es else ", with a delivery date"
    else:
        text += ", creados" if es else ", created"
    text += f" {_dates(data, es)}"
    if total > shown:
        text += f"; aquí se muestran {shown}" if es else f"; showing the newest {shown}"
    return text + (":" if shown else ".")
