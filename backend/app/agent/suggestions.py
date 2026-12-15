"""Options the user can pick with one click, offered with the assistant's reply.

When the assistant needs a value that must come from a list (a zone, a
shipper, a status, ...) the tools record that list here for the current
turn. The chat response carries it as `suggestions`; the web app shows the
options as buttons and filters them as the user types. Only the latest turn
of a conversation counts, so options never outlive the question they answer.
"""

from dataclasses import dataclass
import time

SUGGESTION_TTL_SECONDS = 30 * 60
_MAX_CONVERSATIONS = 2000
# Enough for every zone of a region, so typing can filter the full list.
MAX_SUGGESTED_OPTIONS = 300


@dataclass(frozen=True)
class SuggestedOption:
    value: str
    """Sent back as the user's message when the option is picked."""
    label: str
    """What the button shows."""


@dataclass(frozen=True)
class Suggestions:
    field: str
    """What the options are for, e.g. "zone"; the web app titles the list with it."""
    options: tuple[SuggestedOption, ...]


@dataclass
class _Entry:
    turn_id: str
    suggestions: Suggestions | None
    created_at: float


class SuggestionStore:
    """In-memory, the latest turn's options per conversation thread."""

    def __init__(self, ttl_seconds: float = SUGGESTION_TTL_SECONDS) -> None:
        self._ttl = ttl_seconds
        self._entries: dict[str, _Entry] = {}

    def put(self, thread_id: str, turn_id: str, suggestions: Suggestions) -> None:
        if not suggestions.options:
            return
        self._purge()
        options = suggestions.options[:MAX_SUGGESTED_OPTIONS]
        self._entries[thread_id] = _Entry(
            turn_id, Suggestions(suggestions.field, options), time.monotonic()
        )

    def clear(self, thread_id: str, turn_id: str) -> None:
        """A later step of the turn resolved the value: the options no longer apply."""
        entry = self._entries.get(thread_id)
        if entry is not None and entry.turn_id == turn_id:
            del self._entries[thread_id]

    def get(self, thread_id: str, turn_id: str) -> Suggestions | None:
        entry = self._entries.get(thread_id)
        if entry is None or entry.turn_id != turn_id:
            return None
        if time.monotonic() - entry.created_at > self._ttl:
            del self._entries[thread_id]
            return None
        return entry.suggestions

    def forget(self, thread_id: str) -> None:
        self._entries.pop(thread_id, None)

    def _purge(self) -> None:
        cutoff = time.monotonic() - self._ttl
        for key in [k for k, v in self._entries.items() if v.created_at < cutoff]:
            del self._entries[key]
        while len(self._entries) >= _MAX_CONVERSATIONS:
            del self._entries[next(iter(self._entries))]
