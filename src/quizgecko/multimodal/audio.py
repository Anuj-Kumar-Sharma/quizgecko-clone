
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from quizgecko.core.config import settings
from quizgecko.core.llm import (
    TEXT_OUTPUT,
    get_chat_model,
    get_openrouter_client,
    require_model,
)

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm", ".aac"}
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # upload limit of the transcription endpoint

SUMMARY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Summarize the transcript in a few short bullet points. Use only what it says.",
        ),
        ("human", "{transcript}"),
    ]
)

class TranscriptSegment(BaseModel):
    start: float  # seconds from the beginning
    end: float
    text: str

class Transcript(BaseModel):
    text: str
    segments: list[TranscriptSegment] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


def transcribe_audio(path: str | Path) -> Transcript:
    """Transcribe a local audio file, with timestamps when the model gives them."""
    path = Path(path)
    if path.suffix.lower() not in AUDIO_EXTENSIONS:
        raise ValueError(f"Unsupported audio type: {path.suffix or path.name}")
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if path.stat().st_size > MAX_AUDIO_BYTES:
        raise ValueError(f"{path.name} is over 25 MB. Split or compress it first.")
    
    model = require_model(settings.openrouter_audio_model, "OPENROUTER_AUDIO_MODEL")

    # "verbose_json" asks for timestamps. Some models reject it.
    response = get_openrouter_client().audio.transcriptions.create(
        model=model,
        file=path,
        response_format="verbose_json",
        timestamp_granularities=["segment"],
    )

    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("The transcription came back empty. Does the file have speech?")

    segments = [
        TranscriptSegment(start=s.start, end=s.end, text=s.text.strip())
        for s in getattr(response, "segments", None) or []
    ]

    metadata = {"filename": path.name, "extraction_method": "transcription", "model": model}
    # Only record what the provider actually returned.
    for name in ("language", "duration"):
        value = getattr(response, name, None)
        if value is not None:
            metadata[name] = value

    return Transcript(text=text, segments=segments, metadata=metadata)


def summarize_audio(path: str | Path) -> str:
    """Transcribe an audio file, then summarize it with a text model."""
    # Checked first, so a missing setting fails before we pay for transcription.
    model = require_model(settings.openrouter_text_model, "OPENROUTER_TEXT_MODEL")

    chain = (
        # RunnableLambda turns an ordinary function into a chain step.
        RunnableLambda(transcribe_audio)
        | RunnableLambda(lambda transcript: {"transcript": transcript.text})
        | SUMMARY_PROMPT
        | get_chat_model(model)
        | TEXT_OUTPUT
    )
    return chain.invoke(path)
