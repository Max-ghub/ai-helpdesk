from contextlib import asynccontextmanager

from fastapi import FastAPI
from langchain.chat_models import init_chat_model
from qdrant_client import AsyncQdrantClient
from sentence_transformers import SentenceTransformer

from app.core.config import settings
from app.core.logging import configure_logging

from app.api.chat import router as chat_router
from app.services.indexing import index_documents
from app.services.qdrant import ensure_collection

configure_logging(settings.log_level)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.qdrant = AsyncQdrantClient(url=settings.qdrant_url)

    try:
        app.state.llm = init_chat_model(
            model_provider=settings.model_provider,
            model=settings.model_code,
            api_key=settings.model_api_key,
            temperature=0.3,
            max_tokens=1024,
            timeout=30,
            max_retries=2,
        )

        app.state.embed = SentenceTransformer(
            model_name_or_path=settings.embedding_model,
            device=settings.embedding_device.lower(),
        )

        await ensure_collection(
            app.state.qdrant,
            app.state.embed.get_embedding_dimension(),
        )

        # await index_documents(
        #     app.state.qdrant,
        #     app.state.embed
        # )

        yield
    finally:
        await app.state.qdrant.close()


app = FastAPI(
    title=settings.app_name,
    debug=settings.debug,
    lifespan=lifespan,
)
app.include_router(chat_router)
