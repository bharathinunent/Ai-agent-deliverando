"""Validated request and response models for chat endpoints."""

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str = Field(min_length=1, max_length=128)

    @field_validator("message", "conversation_id")
    @classmethod
    def require_non_whitespace(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str


class LoginRequest(BaseModel):
    """Login payload forwarded unchanged to Deliverando's authenticate endpoint."""

    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=256)
    rememberMe: bool = False
    deviceType: str = Field(default="w", min_length=1, max_length=16)
    signInType: str = Field(default="STANDARD", min_length=1, max_length=32)
