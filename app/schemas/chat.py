from uuid import UUID

from pydantic import BaseModel


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    request_id: UUID
    answer: str
    sources: list[str]
