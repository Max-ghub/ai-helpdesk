from fastapi import FastAPI

from app.core.config import settings
from app.core.logging import configure_logging

from app.api.chat import router as chat_router

configure_logging(settings.log_level)

app = FastAPI(title=settings.app_name, debug=settings.debug)
app.include_router(chat_router)
