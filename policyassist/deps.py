"""FastAPI dependencies shared by the public and admin routes."""

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

import psycopg
from fastapi import Depends, Header, HTTPException

from policyassist.config import Settings, get_settings
from policyassist.db import connect
from policyassist.llm import LiteLLMClient, LLMClient
from policyassist.users import User, get_user

logger = logging.getLogger(__name__)


@dataclass
class Services:
    """Heavy, shared objects. Built once; swapped for fakes in tests."""

    settings: Settings
    llm: LLMClient
    embedder: object
    reranker: object
    database_url: str | None = None


@lru_cache
def get_services() -> Services:
    from policyassist.ingest.embed import Embedder
    from policyassist.retrieval.rerank import Reranker

    return Services(settings=get_settings(), llm=LiteLLMClient(), embedder=Embedder(), reranker=Reranker())


def get_conn(services: Services = Depends(get_services)) -> Iterator[psycopg.Connection]:
    conn = connect(services.database_url)
    try:
        yield conn
    finally:
        conn.close()


def current_user(x_user: str | None = Header(default=None),
                 services: Services = Depends(get_services)) -> User:
    if services.settings.app_env != "dev":
        # fail closed: header auth must never ship; plug SSO in here
        raise HTTPException(status_code=401, detail="X-User auth is only enabled in dev")
    user = get_user(x_user) if x_user else None
    if user is None:
        raise HTTPException(status_code=401, detail="Unknown user")
    return user


def require_admin(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    return user
