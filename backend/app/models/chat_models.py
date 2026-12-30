"""Validated request and response models for chat endpoints."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str = Field(min_length=1, max_length=128)
    # Set when the user pressed the Confirm or Cancel button under a prepared
    # action (message is then the button's text). Confirm skips the model's
    # decision step, so the change is sent sooner.
    choice: Literal["confirm", "cancel"] | None = None

    @field_validator("message", "conversation_id")
    @classmethod
    def require_non_whitespace(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class SuggestedOptionModel(BaseModel):
    value: str
    """Sent as the user's message when picked."""
    label: str


class SuggestionsModel(BaseModel):
    """Values the answer asks the user to choose from, shown as buttons."""

    field: str
    options: list[SuggestedOptionModel]


Scalar = str | int | float | bool | None


class DisplayFieldModel(BaseModel):
    key: str
    """A fixed name the web app translates, e.g. "customerOrder"."""
    value: Scalar


class DisplayEventModel(BaseModel):
    status: Scalar = None
    time: Scalar = None
    fields: list[DisplayFieldModel] = []


class DisplayBlockModel(BaseModel):
    """Shipment data behind the answer, shown as a card, table or timeline.

    See `app.agent.display` for the kinds and what each carries.
    """

    kind: Literal["shipment", "shipments", "history", "review", "result", "page"]
    page: Literal["shipment", "trips", "drivers", "uploads"] | None = None
    action: str | None = None
    ok: bool | None = None
    shipment_id: Scalar = None
    status: Scalar = None
    total: int | None = None
    fields: list[DisplayFieldModel] = []
    columns: list[str] = []
    rows: list[dict[str, Scalar]] = []
    events: list[DisplayEventModel] = []
    problems: list[dict[str, Any]] = []


class ChatResponse(BaseModel):
    conversation_id: str
    # Set when the reply is saved in the history; feedback refers to it.
    message_id: str | None = None
    answer: str
    # True when the answer asks the user to confirm a prepared write action,
    # so the client can offer Confirm / Cancel buttons.
    requires_confirmation: bool = False
    suggestions: SuggestionsModel | None = None
    display: list[DisplayBlockModel] | None = None


class ConversationSummaryModel(BaseModel):
    id: str
    title: str
    updated_at: datetime
    message_count: int


class ConversationListModel(BaseModel):
    conversations: list[ConversationSummaryModel]


class SavedMessageModel(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    text: str
    sent_at: datetime
    attachment: str | None = None
    requires_confirmation: bool = False
    suggestions: SuggestionsModel | None = None
    display: list[DisplayBlockModel] | None = None
    feedback: Literal["up", "down"] | None = None


class ConversationModel(BaseModel):
    id: str
    messages: list[SavedMessageModel]


class FeedbackRequest(BaseModel):
    # null takes the feedback back.
    feedback: Literal["up", "down"] | None


class LoginRequest(BaseModel):
    """Login payload forwarded unchanged to Deliverando's authenticate endpoint."""

    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=256)
    rememberMe: bool = False
    deviceType: str = Field(default="w", min_length=1, max_length=16)
    signInType: str = Field(default="STANDARD", min_length=1, max_length=32)
