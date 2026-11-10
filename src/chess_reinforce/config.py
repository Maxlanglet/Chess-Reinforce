from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings, read from environment variables prefixed with CHESS_."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="CHESS_",
        extra="ignore",
    )

    # Training Config env vars
    max_plies: int = Field(default=300, ge=1)
    stockfish_path: Path = Path("stockfish")  # CHESS_STOCKFISH_PATH in .env


@lru_cache
def get_settings() -> Settings:
    """Return the settings, loaded once per process."""
    return Settings()
