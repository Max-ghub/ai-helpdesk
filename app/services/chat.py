from langchain_core.language_models import BaseChatModel


async def get_answer(llm: BaseChatModel, question: str) -> str:
    resp = await llm.ainvoke(question)
    print(resp.text)
    return resp.text
