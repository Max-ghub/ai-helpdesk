from langchain.chat_models import BaseChatModel

from app.integrations.llm import model


def get_llm() -> BaseChatModel:
    return model
