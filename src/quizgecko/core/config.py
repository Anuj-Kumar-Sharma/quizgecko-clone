from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openrouter_api_key: str
    openrouter_text_model: str | None = None
    openrouter_vision_model: str | None = None
    openrouter_audio_model: str | None = None
    openrouter_embedding_model: str | None = None
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None

    database_url: str = "postgresql://quizgecko:quizgecko@localhost:5432/quizgecko"
    s3_endpoint_url: str = "http://localhost:9000"
    s3_access_key: str = "quizgecko"
    s3_secret_key: str = "quizgecko-secret"
    s3_bucket: str = "quizgecko"
    s3_region: str = ""  # empty for MinIO
    max_upload_mb: int = 25  # the transcription endpoint's own limit
    max_sources_per_workspace: int = 20
    max_question_chars: int = 2000

    model_config = SettingsConfigDict(
        env_file=".env",  # relative to the folder you run commands from
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()