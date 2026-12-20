import logging
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter
from fastapi.params import Depends
from langchain.chat_models import BaseChatModel

from app.schemas.chat import ChatResponse, ChatRequest
from app.services.chat import get_answer
from app.api.dependencies import get_llm

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/chat")
async def chat(
    body: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
) -> ChatResponse:
    request_id = uuid4()
    logger.info("Запрос получен: request_id=%s", request_id)

    answer = await get_answer(llm, body.question)

    return ChatResponse(
        request_id=request_id,
        answer=answer,
    )
