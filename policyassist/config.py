from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parent.parent  # project root: relative paths resolve here, not the cwd


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://helios:helios@localhost:5434/helios"
    llm_model: str = "gpt-4.1-mini"
    llm_small_model: str = "gpt-4o-mini"
    judge_model: str = "gpt-4.1-mini"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    route_threshold: float = 4.0
    trace_path: str = str(ROOT / "traces" / "traces.jsonl")
    feedback_path: str = str(ROOT / "traces" / "feedback.jsonl")
    storage_dir: str = str(ROOT / "storage")
    max_upload_mb: int = 10
    cache_enabled: bool = True
    # X-User header auth is a demo stand-in. Off unless APP_ENV=dev is set explicitly,
    # so a deployment that forgets the variable fails closed.
    app_env: str = "prod"


@lru_cache
def get_settings() -> Settings:
    return Settings()
