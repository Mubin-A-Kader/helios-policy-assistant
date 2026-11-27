from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://helios:helios@localhost:5434/helios"
    llm_model: str = "gpt-4.1"
    llm_small_model: str = "gpt-4.1-mini"
    judge_model: str = "gpt-4.1"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    route_threshold: float = 4.0
    trace_path: str = "traces/traces.jsonl"
    feedback_path: str = "traces/feedback.jsonl"
    cache_enabled: bool = True
    # X-User header auth is a demo stand-in; refuse it anywhere but local dev
    app_env: str = "dev"


@lru_cache
def get_settings() -> Settings:
    return Settings()
