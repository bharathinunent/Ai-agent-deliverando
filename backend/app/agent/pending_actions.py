"""Write actions waiting for the user's confirmation.

A write tool never changes anything itself: it stores the exact request it
would send and returns a summary plus a confirmation id. The request is sent
only when `confirm_shipment_action` names that id, from the same conversation,
in a later user message than the one that prepared it. The model therefore
cannot prepare and execute a write in one go: the user always sees the
summary and has to answer before anything is sent.
"""

from dataclasses import dataclass, field
import secrets
import time
from typing import Any

PENDING_ACTION_TTL_SECONDS = 15 * 60


@dataclass
class PendingAction:
    kind: str
    payload: dict[str, Any]
    summary: dict[str, Any]
    thread_id: str
    turn_id: str
    created_at: float = field(default_factory=time.monotonic)


class PendingActionStore:
    """In-memory store, scoped per conversation thread, with expiry."""

    def __init__(self, ttl_seconds: float = PENDING_ACTION_TTL_SECONDS) -> None:
        self._ttl = ttl_seconds
        self._actions: dict[str, PendingAction] = {}

    def add(self, action: PendingAction) -> str:
        self._purge()
        # A newer preparation in the same conversation replaces older ones, so
        # "yes" can only ever refer to the summary the user saw last.
        for key in [k for k, v in self._actions.items() if v.thread_id == action.thread_id]:
            del self._actions[key]
        confirmation_id = secrets.token_hex(3).upper()
        self._actions[confirmation_id] = action
        return confirmation_id

    def get(self, confirmation_id: str, thread_id: str) -> PendingAction | None:
        self._purge()
        action = self._actions.get(confirmation_id.strip().upper())
        if action is None or action.thread_id != thread_id:
            return None
        return action

    def prepared_in_turn(self, thread_id: str, turn_id: str) -> bool:
        """True when this turn of the conversation left an action awaiting a yes/no."""
        return self.prepared_in(thread_id, turn_id) is not None

    def prepared_in(self, thread_id: str, turn_id: str) -> str | None:
        """Confirmation id of the action this turn of the conversation prepared, if any."""
        self._purge()
        return next(
            (
                key
                for key, v in self._actions.items()
                if v.thread_id == thread_id and v.turn_id == turn_id
            ),
            None,
        )

    def discard(self, thread_id: str) -> None:
        """Drop every action waiting in this conversation (the user declined)."""
        for key in [k for k, v in self._actions.items() if v.thread_id == thread_id]:
            del self._actions[key]

    def pop(self, confirmation_id: str, thread_id: str) -> PendingAction | None:
        action = self.get(confirmation_id, thread_id)
        if action is not None:
            del self._actions[confirmation_id.strip().upper()]
        return action

    def _purge(self) -> None:
        cutoff = time.monotonic() - self._ttl
        for key in [k for k, v in self._actions.items() if v.created_at < cutoff]:
            del self._actions[key]
