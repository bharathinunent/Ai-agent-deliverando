"""Recognise, without the model, a request to create a shipment that names no type.

The shipment type decides which details are needed, so it is asked first and
offered as buttons. Doing this in code rather than leaving it to the model
makes the buttons appear every time, at no extra model call.
"""

import re
import unicodedata

_CREATE_WORDS = {
    "create", "crear", "crea", "creame", "creemos", "new", "nuevo", "nueva",
    "generate", "generar", "genera", "register", "registrar", "registra",
    "make", "hacer", "haz", "book", "agendar", "agenda", "ingresar", "ingresa",
}
_SHIPMENT_WORDS = {
    "shipment", "shipments", "envio", "envios", "despacho", "despachos",
    "package", "packages", "paquete", "paquetes", "parcel", "bulto", "bultos",
    "delivery", "entrega",
}
# Names that can only mean a type. Words such as "delivery" or "pick up"
# also appear in ordinary requests ("pick-up date tomorrow"), so they are not here.
_TYPE_NAMES = (
    "standard", "estandar", "transfer", "transferencia", "traspaso", "traslado",
    "spot", "puntual", "reverse", "reversa", "inversa", "inverso", "devolucion",
    "return", "returns", "punto a punto", "between stores", "entre tiendas",
)
# A number this long is an existing shipment, e.g. "new status for 734407".
_SHIPMENT_NUMBER = re.compile(r"\d{5,}")


def _words(text: str) -> list[str]:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", plain)


def asks_to_create_shipment(message: str) -> bool:
    words = set(_words(message))
    if _SHIPMENT_NUMBER.search(message):
        return False
    return bool(words & _CREATE_WORDS) and bool(words & _SHIPMENT_WORDS)


def names_shipment_type(message: str) -> bool:
    padded = f" {' '.join(_words(message))} "
    return any(f" {name} " in padded for name in _TYPE_NAMES)


def needs_shipment_type(message: str) -> bool:
    """A request to create a shipment that does not say which type."""
    return asks_to_create_shipment(message) and not names_shipment_type(message)
