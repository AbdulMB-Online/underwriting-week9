"""Application settings, read from UW_* environment variables or a local .env file."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="UW_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://underwriting:underwriting@localhost:5432/underwriting"
    llm_max_attempts: int = 3
    llm_timeout_seconds: float = 60.0
