
from typing import Literal

from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ConfigDict, Field

from quizgecko.core.config import settings
from quizgecko.core.llm import get_chat_model, require_model

SourceType = Literal["pdf", "image", "audio"]

EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Extract information from the learning material. "
            "Use only what the material says.",
        ),
        ("human", "{text}"),
    ]
)



class ModelExtraction(BaseModel):
    """What we ask the model to fill in."""

    # Strict JSON schemas require that no extra fields are allowed.
    model_config = ConfigDict(extra="forbid")

    title: str = Field(description="A short title for the material")
    content: str = Field(description="The main information, in clear prose")
    key_terms: list[str] = Field(description="Important terms from the material")


class ExtractedContent(BaseModel):
    """The result. Code, not the model, sets source_type and metadata."""

    source_type: SourceType
    title: str
    content: str
    metadata: dict = Field(default_factory=dict)



def extract_structured(text: str, source_type: SourceType) -> ExtractedContent:
    """Extract a title, content and key terms from text."""
    if not text.strip():
        raise ValueError("There is no text to extract from.")
    model = require_model(settings.openrouter_text_model, "OPENROUTER_TEXT_MODEL")

    # Only use providers that can follow the schema.
    llm = get_chat_model(model, openrouter_provider={"require_parameters": True})
    # The answer comes back as a validated ModelExtraction object, not as text.
    structured_llm = llm.with_structured_output(
        ModelExtraction, method="json_schema", strict=True
    )

    chain = EXTRACTION_PROMPT | structured_llm
    try:
        extraction = chain.invoke({"text": text})
    except OutputParserException as error:
        raise RuntimeError(f"The model's answer did not match the schema: {error}") from error

    return ExtractedContent(
        source_type=source_type,
        title=extraction.title,
        content=extraction.content,
        metadata={"key_terms": extraction.key_terms, "model": model},
    )
