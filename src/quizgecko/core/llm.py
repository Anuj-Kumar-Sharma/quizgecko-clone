from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_openrouter import ChatOpenRouter
from openai import OpenAI

from quizgecko.core.config import settings


def get_chat_model(model: str, **options) -> ChatOpenRouter:
    """Return a LangChain chat model that talks to OpenRouter.

    `options` are passed to ChatOpenRouter, such as `plugins`.
    """
    return ChatOpenRouter(model=model, api_key=settings.openrouter_api_key, **options)

def get_openrouter_client() -> OpenAI:
    """Return an OpenAI SDK client that talks to OpenRouter (for transcription)."""
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=settings.openrouter_api_key,
    )

def require_model(model: str | None, variable: str) -> str:
    """Return the configured model ID, or explain which variable to set."""
    if not model or not model.strip():
        raise ValueError(f"{variable} is not set. Add a model ID to your .env file.")
    return model.strip()

TEXT_OUTPUT = StrOutputParser()
