"""Turn values written the way people write them into the values the API needs.

Users type "tomorrow", "9 8765 4321", "two boxes", "2,5 kg" or "10am to 3pm"
rather than ISO dates, international phones and whole hours. These helpers
normalise such text before validation, so it does not matter whether the
model or the user converted it first. Anything that cannot be read is
returned unchanged, so validation still reports it in its usual words.
"""

from datetime import date, datetime, timedelta
import re
from typing import Any
import unicodedata

# Deliverando operates in Chile: a 9-digit number starting with 9 is a local
# mobile, written without the country code.
DEFAULT_COUNTRY_CODE = "56"
_LOCAL_MOBILE = re.compile(r"^9\d{8}$")

_TRUE = {"yes", "y", "si", "s", "true", "1", "x", "ok", "sure", "claro", "dale"}
_FALSE = {"no", "n", "false", "0", "nope"}

_NUMBER_WORDS = {
    "one": 1, "a": 1, "an": 1, "single": 1, "uno": 1, "una": 1, "un": 1,
    "two": 2, "dos": 2, "pair": 2, "three": 3, "tres": 3, "four": 4, "cuatro": 4,
    "five": 5, "cinco": 5, "six": 6, "seis": 6,
}

_MONTHS = {
    "jan": 1, "january": 1, "ene": 1, "enero": 1,
    "feb": 2, "february": 2, "febrero": 2,
    "mar": 3, "march": 3, "marzo": 3,
    "apr": 4, "april": 4, "abr": 4, "abril": 4,
    "may": 5, "mayo": 5,
    "jun": 6, "june": 6, "junio": 6,
    "jul": 7, "july": 7, "julio": 7,
    "aug": 8, "august": 8, "ago": 8, "agosto": 8,
    "sep": 9, "sept": 9, "september": 9, "septiembre": 9, "setiembre": 9,
    "oct": 10, "october": 10, "octubre": 10,
    "nov": 11, "november": 11, "noviembre": 11,
    "dec": 12, "december": 12, "dic": 12, "diciembre": 12,
}

_WEEKDAYS = {
    "monday": 0, "mon": 0, "lunes": 0,
    "tuesday": 1, "tue": 1, "tues": 1, "martes": 1,
    "wednesday": 2, "wed": 2, "miercoles": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3, "jueves": 3,
    "friday": 4, "fri": 4, "viernes": 4,
    "saturday": 5, "sat": 5, "sabado": 5,
    "sunday": 6, "sun": 6, "domingo": 6,
}

_RELATIVE_DAYS = {
    "today": 0, "hoy": 0,
    "tomorrow": 1, "manana": 1,
    "day after tomorrow": 2, "the day after tomorrow": 2, "pasado manana": 2,
}
_NEXT_WORDS = {"next", "proximo", "proxima", "siguiente"}
_FILLER_WORDS = {"on", "the", "this", "el", "la", "este", "esta", "de", "del", "of"}
_NUMERIC_DATE_FORMATS = ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y",
                         "%Y/%m/%d")


def fold(text: str) -> str:
    """Lowercase without accents, so "Mañana" reads as "manana"."""
    decomposed = unicodedata.normalize("NFKD", text.strip().casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", fold(text))


# --------------------------------------------------------------------------- #
# Dates
# --------------------------------------------------------------------------- #


def parse_date(value: Any, today: date | None = None) -> Any:
    """A date from ISO, day-first numbers, month names, weekdays or "tomorrow"."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date) or not isinstance(value, str):
        return value
    today = today or date.today()
    text = value.strip()
    if not text:
        return value
    for parse in (_iso_date, _numeric_date, _relative_date, _weekday_date, _named_date):
        found = parse(text, today)
        if found is not None:
            return found
    return value


def _iso_date(text: str, today: date) -> date | None:
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _numeric_date(text: str, today: date) -> date | None:
    compact = text.replace(" ", "")
    for fmt in _NUMERIC_DATE_FORMATS:
        try:
            return datetime.strptime(compact, fmt).date()
        except ValueError:
            continue
    # Month-first only when it cannot be day-first, e.g. 12/24/2026.
    match = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})(?:[/.-](\d{2,4}))?", compact)
    if not match:
        return None
    first, second = int(match.group(1)), int(match.group(2))
    day, month = (first, second) if second <= 12 else (second, first)
    year = _year(match.group(3))
    return _upcoming(day, month, year, today)


def _relative_date(text: str, today: date) -> date | None:
    words = [w for w in _words(text) if w not in {"for", "para"}]
    phrase = " ".join(words)
    if phrase in _RELATIVE_DAYS:
        return today + timedelta(days=_RELATIVE_DAYS[phrase])
    match = re.fullmatch(r"(?:in|en|within|dentro de) (\d{1,3}|\w+) (?:days?|dias?)", phrase)
    if match:
        amount = match.group(1)
        days = int(amount) if amount.isdigit() else _NUMBER_WORDS.get(amount)
        if days is not None:
            return today + timedelta(days=days)
    return None


def _weekday_date(text: str, today: date) -> date | None:
    words = [w for w in _words(text) if w not in _FILLER_WORDS]
    is_next = bool(words) and words[0] in _NEXT_WORDS
    if is_next:
        words = words[1:]
    elif len(words) == 2 and words[1] in _NEXT_WORDS:  # "lunes proximo"
        words, is_next = words[:1], True
    if len(words) != 1 or words[0] not in _WEEKDAYS:
        return None
    ahead = (_WEEKDAYS[words[0]] - today.weekday()) % 7
    if ahead == 0 and is_next:
        ahead = 7
    return today + timedelta(days=ahead)


def _named_date(text: str, today: date) -> date | None:
    """ "24 Dec", "Dec 24th 2026", "24 de diciembre", "martes 24 de diciembre"."""
    words = [w for w in _words(text) if w not in _FILLER_WORDS and w not in _WEEKDAYS]
    month = next((_MONTHS[w] for w in words if w in _MONTHS), None)
    if month is None:
        return None
    numbers = [int(re.sub(r"(st|nd|rd|th)$", "", w)) for w in words
               if re.fullmatch(r"\d{1,4}(st|nd|rd|th)?", w)]
    days = [n for n in numbers if 1 <= n <= 31]
    years = [n for n in numbers if n >= 2000]
    if not days:
        return None
    return _upcoming(days[0], month, years[0] if years else None, today)


def _year(text: str | None) -> int | None:
    if not text:
        return None
    year = int(text)
    return year + 2000 if year < 100 else year


def _upcoming(day: int, month: int, year: int | None, today: date) -> date | None:
    """The date; without a year, the next time it comes round."""
    try:
        if year is not None:
            return date(year, month, day)
        found = date(today.year, month, day)
        return found if found >= today else date(today.year + 1, month, day)
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Phones, numbers, yes/no, hours, names
# --------------------------------------------------------------------------- #


def parse_phone(value: Any) -> Any:
    """'+56 9 1234 5678', '9 1234 5678', '0056912345678' -> '+56912345678'."""
    if isinstance(value, int):
        value = str(value)
    if not isinstance(value, str):
        return value
    compact = re.sub(r"[\s\-().]", "", value)
    if compact.startswith("00"):
        compact = "+" + compact[2:]
    if compact.startswith("+") or not compact.isdigit():
        return compact
    if _LOCAL_MOBILE.match(compact):
        return f"+{DEFAULT_COUNTRY_CODE}{compact}"
    if 10 <= len(compact) <= 15:
        return f"+{compact}"
    return compact


def parse_count(value: Any) -> Any:
    """'3', '3 boxes', 'two', 'dos bultos' -> the number."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if not isinstance(value, str):
        return value
    digits = re.search(r"\d+", value)
    if digits:
        return int(digits.group())
    for word in _words(value):
        if word in _NUMBER_WORDS and word not in {"a", "an"}:
            return _NUMBER_WORDS[word]
    words = _words(value)
    if words and words[0] in {"a", "an"}:
        return 1
    return value


def parse_weight_kg(value: Any) -> Any:
    """'2.5 kg', '2,5 kilos', '500 g' -> kilograms."""
    if not isinstance(value, str):
        return value
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*([a-z]*)", fold(value))
    if not match:
        return value
    amount = float(match.group(1).replace(",", "."))
    unit = match.group(2)
    if unit in {"g", "gr", "grs", "gram", "grams", "gramos"}:
        return amount / 1000
    return amount


def parse_bool(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, str):
        return value
    folded = " ".join(_words(value))
    if folded in _TRUE:
        return True
    if folded in _FALSE:
        return False
    return value


def parse_hour(value: str) -> str:
    """'10', '10:00', '10.00', '10am', '3 pm', '15 hrs' -> the web app's 'H:00'.

    Raises ValueError for anything that is not a whole hour.
    """
    match = re.match(
        r"^\s*(\d{1,2})(?:[:.]00)?\s*(am|pm|a\.m\.|p\.m\.|h|hs|hrs|horas)?\s*$",
        value.casefold(),
    )
    if not match:
        raise ValueError(f"'{value}' is not a whole hour like 10:00")
    hour = int(match.group(1))
    suffix = (match.group(2) or "").replace(".", "")
    if suffix == "pm" and hour < 12:
        hour += 12
    elif suffix == "am" and hour == 12:
        hour = 0
    return f"{hour}:00"


def split_window(value: Any) -> tuple[str, str | None] | None:
    """'10-15', '10am to 3pm', 'entre 10 y 15', 'from 11' -> (start, end)."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = fold(value)
    text = re.sub(r"^\s*(between|from|entre|desde|de)\s+", "", text)
    parts = re.split(r"\s*(?:-|–|to|until|till|and|a|y|hasta)\s+|\s*-\s*", text, maxsplit=1)
    start = parts[0].strip()
    end = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
    return start, end


def split_full_name(full: str) -> tuple[str, str | None]:
    """'Juan Pérez Soto' -> ('Juan', 'Pérez Soto')."""
    first, _, last = full.strip().partition(" ")
    return first, last.strip() or None


# --------------------------------------------------------------------------- #
# Package types by weight
# --------------------------------------------------------------------------- #

_WEIGHT_TEXT = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*(kg|kgs|kilo|kilos|g|gr|grs)\s*$")
_RANGE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:-|–|to|a)\s*(\d+(?:[.,]\d+)?)\s*kg")


def weight_in_text(text: str) -> float | None:
    """The weight when the whole text is one, e.g. '3 kg' or '500 g'."""
    if not _WEIGHT_TEXT.match(fold(text)):
        return None
    weight = parse_weight_kg(text)
    return weight if isinstance(weight, float) else None


def weight_range(label: str) -> tuple[float, float] | None:
    """The kg range a package type name covers, e.g. 'Small (0-4 kg)' -> (0, 4)."""
    match = _RANGE.search(fold(label))
    if not match:
        return None
    low, high = (float(g.replace(",", ".")) for g in match.groups())
    return (low, high) if low <= high else None
