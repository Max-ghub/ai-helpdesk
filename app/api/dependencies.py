from langchain.chat_models import BaseChatModel
from qdrant_client import AsyncQdrantClient
from starlette.requests import Request

from sentence_transformers import SentenceTransformer


def get_llm(request: Request) -> BaseChatModel:
    return request.app.state.llm


def get_embed(request: Request) -> SentenceTransformer:
    return request.app.state.embed


def get_qdrant(request: Request) -> AsyncQdrantClient:
    return request.app.state.qdrant
