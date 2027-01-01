import logging
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends
from langchain_core.language_models import BaseChatModel
from qdrant_client import AsyncQdrantClient
from sentence_transformers import SentenceTransformer

from app.api.dependencies import get_llm, get_embed, get_qdrant
from app.schemas.chat import ChatResponse, ChatRequest
from app.services.chat import get_answer


logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/chat")
async def chat(
    body: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    embed: Annotated[SentenceTransformer, Depends(get_embed)],
    qdrant: Annotated[AsyncQdrantClient, Depends(get_qdrant)],
) -> ChatResponse:
    request_id = uuid4()
    logger.info("Запрос получен: request_id=%s", request_id)

    answer, sources = await get_answer(
        llm=llm,
        embed=embed,
        qdrant=qdrant,
        question=body.question,
        request_id=request_id,
    )

    return ChatResponse(
        request_id=request_id,
        answer=answer,
        sources=sources,
    )