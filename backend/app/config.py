"""Application configuration module using Pydantic Settings."""

import os
from typing import List, Union
from dotenv import load_dotenv

load_dotenv()

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
    from pydantic import field_validator

    class Settings(BaseSettings):
        """Application configuration settings loaded from environment variables."""

        APP_NAME: str = "YouTube Video Summarizer API"
        APP_VERSION: str = "1.0.0"
        DEBUG: bool = False

        # Model configuration
        MODEL_NAME: str = "MBZUAI/LaMini-Flan-T5-77M"
        DEVICE: str = ""  # auto-detected if empty ("cuda" or "cpu")
        CPU_THREADS: int = 0  # 0 = auto-detect physical cores for optimal CPU speed

        # Summarizer / Tokenizer constraints
        MAX_INPUT_TOKENS: int = 360
        CHUNK_WORD_TARGET: int = 280
        CHUNK_OVERLAP_WORDS: int = 25

        # Generation parameters
        NUM_BEAMS: int = 2
        NO_REPEAT_NGRAM_SIZE: int = 3

        # CORS origins allowed
        CORS_ORIGINS: Union[List[str], str] = [
            "http://localhost:5173",
            "http://localhost:3000",
        ]

        # In-memory LRU cache capacity
        CACHE_MAX_SIZE: int = 128

        @field_validator("CORS_ORIGINS", mode="before")
        @classmethod
        def parse_cors_origins(cls, value: Union[str, List[str]]) -> List[str]:
            """Parse comma-separated strings or preserve list for CORS origins."""
            if isinstance(value, str):
                return [origin.strip() for origin in value.split(",") if origin.strip()]
            return value

        model_config = SettingsConfigDict(
            env_file=".env",
            env_file_encoding="utf-8",
            extra="ignore",
            case_sensitive=True,
        )

except ImportError:
    # Fallback for environments with pydantic v1
    from pydantic import BaseSettings, validator

    class Settings(BaseSettings):  # type: ignore
        """Application configuration settings fallback for pydantic v1."""

        APP_NAME: str = "YouTube Video Summarizer API"
        APP_VERSION: str = "1.0.0"
        DEBUG: bool = False

        MODEL_NAME: str = "MBZUAI/LaMini-Flan-T5-77M"
        DEVICE: str = ""
        CPU_THREADS: int = 0

        MAX_INPUT_TOKENS: int = 360
        CHUNK_WORD_TARGET: int = 280
        CHUNK_OVERLAP_WORDS: int = 25

        NUM_BEAMS: int = 1
        NO_REPEAT_NGRAM_SIZE: int = 3

        CORS_ORIGINS: Union[List[str], str] = [
            "http://localhost:5173",
            "http://localhost:3000",
        ]

        CACHE_MAX_SIZE: int = 128

        @validator("CORS_ORIGINS", pre=True)
        def parse_cors_origins(cls, value: Union[str, List[str]]) -> List[str]:
            if isinstance(value, str):
                return [origin.strip() for origin in value.split(",") if origin.strip()]
            return value

        class Config:
            env_file = ".env"
            env_file_encoding = "utf-8"
            extra = "ignore"
            case_sensitive = True


def get_settings() -> Settings:
    """Instantiate and return settings singleton."""
    return Settings()


settings = get_settings()
