from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    file_ids: list[str] | None = Field(default=None)


class ChatResponse(BaseModel):
    reply: str
    sources: list[str] = Field(default_factory=list)


class UploadResponse(BaseModel):
    file_id: str
    filename: str
    chunks: int
    session_id: str
