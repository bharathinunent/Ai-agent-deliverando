"""Per-request runtime context; credentials are kept outside graph state."""

from dataclasses import dataclass, field
import hashlib

from app.agent.display import DisplayStore
from app.agent.pending_actions import PendingActionStore
from app.agent.suggestions import SuggestionStore
from app.agent.uploads import UploadStore
from app.services.deliverando_api import DeliverandoAPIService


@dataclass(frozen=True)
class AgentRuntimeContext:
    access_token: str
    deliverando_api: DeliverandoAPIService
    # Conversation thread (already scoped to the user) and the id of the user
    # message being answered; write confirmations depend on both.
    thread_id: str = ""
    turn_id: str = ""
    pending_actions: PendingActionStore = field(default_factory=PendingActionStore)
    uploads: UploadStore = field(default_factory=UploadStore)
    suggestions: SuggestionStore = field(default_factory=SuggestionStore)
    display: DisplayStore = field(default_factory=DisplayStore)

    @property
    def user_scope(self) -> str:
        """Return a stable, non-secret namespace for this authenticated token."""
        return hashlib.sha256(self.access_token.encode("utf-8")).hexdigest()
