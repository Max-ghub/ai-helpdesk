from langchain.chat_models import init_chat_model

from app.core.config import settings

model = init_chat_model(
    model_provider=settings.model_provider,
    model=settings.model_code,
    api_key=settings.model_api_key,
    temperature=0.3,
    max_tokens=1024,
    timeout=30,
    max_retries=2,
)
