"""Which Deliverando user an access token belongs to, for the chat history.

Access tokens are encrypted, so the user cannot be read from them, and a user id
sent by the browser could be anyone's. Two checks are made instead: Deliverando
must accept the token on a real call, and Deliverando's own `token` table (only
read here) must list it as live, which gives the user.
"""

import asyncio
import hashlib
import time

from app.services.chatbot_database import ChatbotDatabase
from app.services.deliverando_api import (
    DeliverandoAPIService,
    DeliverandoUnauthorizedError,
    EndpointName,
)

# How long a token that passed both checks is trusted without asking again.
VERIFIED_SECONDS = 5 * 60
_MAX_TOKENS = 5000

# The column ignores case, so the exact token is compared as well.
_OWNER_SQL = """
SELECT user_id FROM token
WHERE token = %(token)s AND BINARY token = %(token)s
  AND token_type = 'BEARER' AND expired = 0 AND revoked = 0
  AND user_id IS NOT NULL
LIMIT 1
"""


class ChatbotUsers:
    def __init__(self, api: DeliverandoAPIService, database: ChatbotDatabase) -> None:
        self._api = api
        self._database = database
        # Token hash -> (user id, when it was last verified).
        self._owners: dict[str, tuple[int, float]] = {}

    async def resolve(self, access_token: str) -> int:
        """The id of the token's user.

        Raises a DeliverandoAPIError when the token is refused or cannot be
        checked, and a DatabaseError when the user cannot be looked up.
        """
        key = _hash(access_token)
        owner = self._owners.get(key)
        if owner is not None and time.monotonic() - owner[1] < VERIFIED_SECONDS:
            return owner[0]
        _, rows = await asyncio.gather(
            self._check_accepted(access_token),
            self._database.select(_OWNER_SQL, {"token": access_token}),
        )
        if not rows:
            raise DeliverandoUnauthorizedError("The access token is not a live one.")
        user_id = int(rows[0]["user_id"])
        self._owners.pop(key, None)
        while len(self._owners) >= _MAX_TOKENS:
            del self._owners[next(iter(self._owners))]
        self._owners[key] = (user_id, time.monotonic())
        return user_id

    def known(self, access_token: str) -> int | None:
        """The user of a token resolved before. A token never changes hands, so
        this does not expire; it does not say the token is still valid."""
        owner = self._owners.get(_hash(access_token))
        return owner[0] if owner is not None else None

    async def _check_accepted(self, access_token: str) -> None:
        if self._api.settings.auth_validation_path is not None:
            return  # checked for every request already
        await self._api.get(EndpointName.SHIPMENT_STATUS_OPTIONS, access_token)


def _hash(access_token: str) -> str:
    return hashlib.sha256(access_token.encode("utf-8")).hexdigest()
