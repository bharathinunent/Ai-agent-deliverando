"""Prepare plain changes, and word their outcome, without the language model.

Like `quick_answers`, but for changes. A sentence such as "change the status of
shipment 734407 to Delivered", or what the "Create shipment" form sends, says
everything the prepare step needs, so it runs at once. Nothing is weaker for
it: the same `ShipmentActionTools` check the values and store the request, and
it is sent only after the user confirms the summary in a later message.

Anything not fully understood returns None and goes to the model.
"""

from dataclasses import dataclass, replace
import re
from typing import Any, Literal

from pydantic import ValidationError

from app.agent.context import AgentRuntimeContext
from app.agent.intents import _CREATE_WORDS, _SHIPMENT_WORDS, _words, needs_shipment_type
from app.agent.suggestions import Suggestions
from app.services.deliverando_api import DeliverandoAPIError
from app.tools.shipment_actions import (
    BULK_CREATE,
    SHIPMENT_CREATE,
    STATUS_UPDATE,
    CreateShipmentInput,
    FieldOptionsInput,
    ShipmentActionTools,
    StatusUpdateInput,
    UploadedShipmentsInput,
    _hand_over,
    shipment_type_code,
)

Language = Literal["en", "es"]
Choice = Literal["confirm", "cancel"]

# --------------------------------------------------------------------------- #
# Yes and no
# --------------------------------------------------------------------------- #

_TYPED_CHOICES: dict[str, tuple[Choice, Language]] = {
    **{text: ("confirm", "en") for text in (
        "yes", "yes confirm", "yes please", "confirm", "go ahead", "yes go ahead")},
    **{text: ("confirm", "es") for text in (
        "si", "si confirmar", "si confirmo", "si por favor", "confirmar", "confirmo")},
    **{text: ("cancel", "en") for text in ("cancel", "no cancel", "no thanks")},
    **{text: ("cancel", "es") for text in ("cancelar", "no cancelar", "no gracias")},
}


def typed_choice(message: str) -> Choice | None:
    """Confirm or cancel, when that is all the message says."""
    found = _TYPED_CHOICES.get(" ".join(_words(message)))
    return found[0] if found else None


def choice_language(message: str) -> Language:
    found = _TYPED_CHOICES.get(" ".join(_words(message)))
    return found[1] if found else "en"


# --------------------------------------------------------------------------- #
# Status changes
# --------------------------------------------------------------------------- #

_NUMBER = r"(?P<number>\d{5,9})"
_STATUS_PATTERNS: tuple[tuple[Language, re.Pattern[str]], ...] = (
    ("en", re.compile(
        r"(?:(?:please|can you|could you|i want to|i need to) )*"
        r"(?:change|set|update|mark|move) (?:the )?(?:status of )?(?:the )?"
        rf"(?:shipment )?(?:number )?{_NUMBER}(?: s)?(?: status)?"
        r"(?: (?:(?:to|as) )?(?:the )?(?:status )?(?P<status>.+?))?(?: please)?"
    )),
    ("en", re.compile(
        r"(?:(?:please|can you|could you|i want to|i need to) )*"
        r"(?:change|set|update) (?:the )?status (?:to|as) (?P<status>.+?) "
        rf"(?:for|of|on) (?:the )?(?:shipment )?(?:number )?{_NUMBER}(?: please)?"
    )),
    ("es", re.compile(
        r"(?:(?:por favor|puedes|quiero|necesito) )*"
        r"(?:cambia|cambiar|actualiza|actualizar|marca|marcar) (?:el )?(?:estado )?"
        rf"(?:del? )?(?:el )?(?:envio )?(?:numero )?{_NUMBER}"
        r"(?: (?:(?:a|al|como|en) )?(?:estado )?(?P<status>.+?))?(?: por favor)?"
    )),
)


_NO_REASON = {"no reason", "none", "skip", "sin motivo", "ninguno"}


@dataclass(frozen=True)
class StatusChange:
    shipment_id: str
    status: str | None  # None: the user has not said which
    language: Language
    # Set once the status is settled and only its reason was asked for.
    reason_field: str | None = None
    reason: str | None = None


def read_status_change(message: str) -> StatusChange | None:
    words = _words(message)
    text = " ".join(words)
    for language, pattern in _STATUS_PATTERNS:
        found = pattern.fullmatch(text)
        if found is None:
            continue
        status = found["status"]
        # "update 734407" could mean any of its details.
        if status is None and not {"status", "estado"} & set(words):
            return None
        return StatusChange(found["number"], status, language)
    return None


# --------------------------------------------------------------------------- #
# The "Create shipment" form
# --------------------------------------------------------------------------- #

# The web app's FORM_MESSAGE, and its label of each field, in both languages
# (src/assets/i18n). A label that is not here only means the model reads it.
_FORM_STARTS: tuple[tuple[str, Language], ...] = (
    ("Create a shipment with these details: ", "en"),
    ("Crea un envío con estos datos: ", "es"),
)
_FORM_LABELS: dict[str, tuple[str, ...]] = {
    "shipment_type": ("Shipment type", "Tipo de envío"),
    "customer_order": ("Customer order", "Orden del cliente"),
    "pickup_date": ("Pick-up date", "Fecha de retiro"),
    "shipper": ("Shipper",),
    "destination_shipper": ("Destination shipper", "Shipper de destino"),
    "sender_first_name": ("Sender first name", "Nombre del remitente"),
    "sender_last_name": ("Sender last name", "Apellido del remitente"),
    "sender_phone": ("Sender phone", "Teléfono del remitente"),
    "sender_email": ("Sender email", "Correo del remitente"),
    "sender_company": ("Sender company", "Empresa del remitente"),
    "origin_state": ("Pick-up region", "Región de retiro"),
    "origin_zone": ("Pick-up comuna", "Comuna de retiro"),
    "origin_address": ("Pick-up address", "Dirección de retiro"),
    "origin_address_line_2": ("Pick-up address line 2", "Dirección de retiro, línea 2"),
    "origin_instructions": ("Pick-up instructions", "Instrucciones de retiro"),
    "recipient_first_name": ("Recipient first name", "Nombre del destinatario"),
    "recipient_last_name": ("Recipient last name", "Apellido del destinatario"),
    "recipient_phone": ("Recipient phone", "Teléfono del destinatario"),
    "recipient_email": ("Recipient email", "Correo del destinatario"),
    "recipient_company": ("Recipient company", "Empresa destinataria"),
    "state": ("Delivery region", "Región de entrega"),
    "zone": ("Delivery comuna", "Comuna de entrega"),
    "address": ("Delivery address", "Dirección de entrega"),
    "address_line_2": ("Delivery address line 2", "Dirección de entrega, línea 2"),
    "zip_code": ("Zip code", "Código postal"),
    "package_type": ("Package type", "Tipo de bulto"),
    "custom_weight_kg": ("Weight (kg)", "Peso (kg)"),
    "number_of_packages": ("Packages", "Bultos"),
    "delivery_window": ("Delivery window", "Ventana de entrega"),
    "customer_ref1": ("Reference 1", "Referencia 1"),
    "customer_ref2": ("Reference 2", "Referencia 2"),
    "delivery_instructions": ("Instructions", "Instrucciones"),
    "notify_by_email": ("Notify by email", "Notificar por correo"),
    "notify_by_phone": ("Notify by phone", "Notificar por teléfono"),
}
_FIELD_OF_LABEL = {
    label: name for name, labels in _FORM_LABELS.items() for label in labels
}


@dataclass(frozen=True)
class ShipmentForm:
    fields: dict[str, str]
    language: Language


def read_shipment_form(message: str) -> ShipmentForm | None:
    """The form's fields; None unless every part of the message is one of them."""
    for start, language in _FORM_STARTS:
        if not message.startswith(start):
            continue
        fields: dict[str, str] = {}
        for part in message[len(start):].split("; "):
            label, separator, value = part.partition(": ")
            name = _FIELD_OF_LABEL.get(label)
            if not separator or name is None or name in fields:
                return None  # e.g. a "; " inside an address
            fields[name] = value
        return ShipmentForm(fields, language)
    return None


# --------------------------------------------------------------------------- #
# "Create a shipment", and nothing else
# --------------------------------------------------------------------------- #

_CREATE_VERBS = _CREATE_WORDS - {"new", "nuevo", "nueva"}
_CREATE_FILLER = _CREATE_WORDS | _SHIPMENT_WORDS | set(
    "i want to would like need please can could you help me a an hi hello "
    "quiero quisiera necesito puedes por favor un una hola".split()
)
_TYPE_HINTS: dict[str, tuple[str, str]] = {
    "STANDARD": ("from a shipper to an address", "de un shipper a una dirección"),
    "TRANSFER": ("from a shipper to another shipper", "de un shipper a otro shipper"),
    "SPOT": ("from an address to another address", "de una dirección a otra dirección"),
    "REVERSE": ("from an address back to a shipper", "de una dirección a un shipper"),
}


def only_asks_to_create(message: str) -> bool:
    words = set(_words(message))
    return (
        needs_shipment_type(message)
        and bool(words & _CREATE_VERBS)
        and not words - _CREATE_FILLER
    )


def type_question(types: Suggestions, message: str) -> str:
    es = bool(set(_words(message)) & {"envio", "envios", "despacho", "paquete", "crear",
                                      "crea", "quiero", "necesito"})
    lines = ["¿Qué tipo de envío quieres crear?" if es
             else "Which type of shipment do you want to create?"]
    for option in types.options:
        try:
            hint = _TYPE_HINTS.get(shipment_type_code(option.value).upper())
        except ValueError:
            hint = None
        lines.append(f"{option.label}: {hint[es]}" if hint else option.label)
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Running them
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class QuickResult:
    answer: str
    tool: str
    args: dict[str, Any]
    result: dict[str, Any]


class QuickActions:
    def __init__(
        self, actions: ShipmentActionTools, *, can_update_status: bool, can_create: bool
    ) -> None:
        self._actions = actions
        self._can_update_status = can_update_status
        self._can_create = can_create
        # Conversation -> (the turn that asked for the status or its reason, the
        # change so far).
        self._asked: dict[str, tuple[str, StatusChange]] = {}

    def recognise(
        self, message: str, thread_id: str, previous_turn: str | None
    ) -> StatusChange | ShipmentForm | None:
        """The change `message` plainly asks for; reads nothing from Deliverando."""
        asked = self._asked.pop(thread_id, None)
        if self._can_create:
            form = read_shipment_form(message)
            if form is not None:
                return form
        if not self._can_update_status:
            return None
        change = read_status_change(message)
        if change is None and asked is not None and asked[0] == previous_turn:
            # The reply to that question; it still has to name a valid value.
            said = " ".join(_words(message))
            if asked[1].reason_field is not None:
                return replace(asked[1], reason=said)
            return replace(asked[1], status=said)
        return change

    def forget(self, thread_id: str) -> None:
        self._asked.pop(thread_id, None)

    async def prepare(
        self, request: StatusChange | ShipmentForm, context: AgentRuntimeContext
    ) -> QuickResult | None:
        """Prepare it for confirmation, or None to leave it to the model."""
        if isinstance(request, ShipmentForm):
            return await self._prepare_shipment(request, context)
        if request.status is None:
            return await self._ask_status(request, context)
        return await self._prepare_status(request, request.status, context)

    async def _prepare_status(
        self, change: StatusChange, wanted: str, context: AgentRuntimeContext
    ) -> QuickResult | None:
        try:
            status = await self._actions.plain_status(wanted, context.access_token)
        except DeliverandoAPIError:
            return None
        if status is None:
            return None
        args = {"shipment_id": change.shipment_id, "status": str(status["id"])}
        reason_field = self._actions.reason_field(status)
        if reason_field is not None and change.reason is None:
            return await self._ask_reason(
                replace(change, reason_field=reason_field), status, context)
        if reason_field is not None and change.reason not in _NO_REASON:
            try:
                reason = await self._actions.plain_reason(
                    change.reason or "", reason_field, context.access_token)
            except DeliverandoAPIError:
                return None
            if reason is None:
                return None  # the user's own words: the model takes them
            args["reason"] = reason
        result = _hand_over(
            await self._actions.prepare_status_update(StatusUpdateInput(**args), context),
            context,
        )
        es = change.language == "es"
        number = change.shipment_id
        if not result.get("ok"):
            if not str(result.get("error", "")).endswith("was not found."):
                return None
            answer = (
                f"No se encontró el envío {number}. Revisa el número, por favor." if es
                else f"Shipment {number} was not found. Please double-check the number."
            )
        else:
            label = (es and status.get("esCL")) or result["summary"]["newStatus"]
            if "note" in result["summary"]:
                answer = (
                    f"El envío {number} ya está en estado {label}. "
                    "¿Quieres enviar el cambio de todas formas?" if es
                    else f"Shipment {number} already has the status {label}. "
                    "Do you want to send the change anyway?"
                )
            else:
                answer = (
                    f"¿Cambiar el envío {number} al estado {label}?" if es
                    else f"Change shipment {number} to {label}?"
                )
        return QuickResult(answer, "prepare_shipment_status_update", args, result)

    async def _ask_status(
        self, change: StatusChange, context: AgentRuntimeContext
    ) -> QuickResult | None:
        args = {"field": "status"}
        result = _hand_over(
            await self._actions.field_options(FieldOptionsInput(**args), context),
            context, resolves=False,
        )
        if not result.get("ok"):
            return None
        self._asked[context.thread_id] = (context.turn_id, change)
        answer = (
            f"¿A qué estado quieres cambiar el envío {change.shipment_id}?"
            if change.language == "es"
            else f"Which status should shipment {change.shipment_id} change to?"
        )
        return QuickResult(answer, "get_field_options", args, result)

    async def _ask_reason(
        self, change: StatusChange, status: dict[str, Any], context: AgentRuntimeContext
    ) -> QuickResult | None:
        args = {"field": change.reason_field}
        result = _hand_over(
            await self._actions.field_options(
                FieldOptionsInput(**args), context),  # type: ignore[arg-type]
            context, resolves=False,
        )
        if not result.get("ok"):
            return None
        self._asked[context.thread_id] = (context.turn_id, change)
        es = change.language == "es"
        label = (es and status.get("esCL")) or status.get("enUS") or change.status
        answer = (
            f"¿Cuál es el motivo para cambiar el envío {change.shipment_id} a {label}? "
            'Si no hay, responde "sin motivo".' if es
            else f"What is the reason for changing shipment {change.shipment_id} to {label}? "
            'If there is none, reply "no reason".'
        )
        return QuickResult(answer, "get_field_options", args, result)

    async def prepare_upload(
        self, context: AgentRuntimeContext, language: Language
    ) -> QuickResult | None:
        """Check an uploaded file sent without a message. None if no row is
        ready, since the model then has to explain what to correct."""
        if not self._can_create:
            return None
        result = _hand_over(
            await self._actions.prepare_uploaded_shipments(UploadedShipmentsInput(), context),
            context,
        )
        if not result.get("ok"):
            return None
        summary, es = result["summary"], language == "es"
        ready, problems = summary["ready"], summary["withProblems"]
        answer = (
            f"Envíos listos para crear: {ready} de {summary['rowsInFile']}." if es
            else f"Shipments ready to create: {ready} of {summary['rowsInFile']}."
        )
        if problems:
            answer += (
                f" Filas con problemas: {problems}; se omitirán si confirmas." if es
                else f" Rows with problems: {problems}; they are skipped if you confirm."
            )
        answer += " ¿Quieres crearlos?" if es else " Do you want to create them?"
        return QuickResult(answer, "prepare_shipments_from_upload", {}, result)

    async def _prepare_shipment(
        self, form: ShipmentForm, context: AgentRuntimeContext
    ) -> QuickResult | None:
        try:
            request = CreateShipmentInput(**form.fields)  # type: ignore[arg-type]
        except ValidationError:
            return None  # the model explains what is wrong
        result = _hand_over(
            await self._actions.prepare_shipment_creation(request, context), context
        )
        if not result.get("ok"):
            return None
        answer = (
            "Revisa los datos del nuevo envío y confirma para crearlo."
            if form.language == "es"
            else "Please check the details of the new shipment and confirm to create it."
        )
        return QuickResult(answer, "prepare_shipment_creation", dict(form.fields), result)


def cancelled_text(language: Language) -> str:
    return (
        "Cancelado. No se hizo ningún cambio." if language == "es"
        else "Cancelled. Nothing was changed."
    )


def done_text(
    kind: str, summary: dict[str, Any], result: dict[str, Any], language: Language
) -> str | None:
    """What a confirmed change did; None when the model should explain it."""
    data = result.get("data")
    if not result.get("ok") or not isinstance(data, dict):
        return None
    es = language == "es"
    if kind == STATUS_UPDATE:
        number = data.get("shipmentId")
        return (
            f"Listo, se cambió el estado del envío {number}." if es
            else f"Done. Shipment {number} is now {summary.get('newStatus')}."
        )
    if kind == SHIPMENT_CREATE:
        number, order = data.get("shipmentId"), data.get("customerOrder")
        name = f"{number} " if number else ""
        text = (
            f"Listo, se creó el envío {name}(orden {order})." if es
            else f"Done. Shipment {name}was created (order {order})."
        )
        if not data.get("activated"):
            text += (
                " Aún no está activado, porque su dirección no se pudo verificar." if es
                else " It is not activated yet, because its address could not be verified."
            )
        return text
    if kind == BULK_CREATE:
        created, failed = data.get("created"), data.get("failed")
        text = f"Listo. Envíos creados: {created}." if es else (
            f"Done. Shipments created: {created}.")
        if failed:
            text += (
                f" Con error: {failed}; los motivos están en la tabla." if es
                else f" Failed: {failed}; the reasons are in the table."
            )
        return text
    return None
