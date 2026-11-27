"""HTTP API: chat (questions and actions), confirm, feedback, health.

Run: uv run uvicorn policyassist.api:app --reload

Auth is a demo stand-in: the X-User header names a user from users.yaml.
In production this would be an SSO token whose group claims feed the ACL.
"""

import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from policyassist.agent.loop import run_agent
from policyassist.agent.router import route
from policyassist.agent.tools import AlreadyDone, NotFound, ToolError, confirm_action
from policyassist.config import Settings, get_settings
from policyassist.db import connect, init_db
from policyassist.generation.answer import Citation
from policyassist.llm import LiteLLMClient, LLMClient
from policyassist.rag import answer_question
from policyassist.redact import redact
from policyassist.tracing import append_jsonl, trace
from policyassist.users import User, get_user, seed_balances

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    services = app.dependency_overrides.get(get_services, get_services)()
    # load both models now: lazy loading made the first user wait ~9 s
    services.embedder.embed_query("warm up")
    getattr(services.reranker, "_model", None)
    try:  # first LLM call opens the HTTPS connection and loads provider code (~6 s); do it now
        services.llm.complete([{"role": "user", "content": "ping"}], model=services.settings.llm_small_model)
    except Exception as exc:  # startup must not fail because the LLM is unreachable
        logger.warning("LLM warm-up failed: %s", exc)
    conn = connect(services.database_url)
    init_db(conn)
    seed_balances(conn)
    conn.close()
    yield


app = FastAPI(title="Helios Policy Assistant", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class PendingOut(BaseModel):
    id: str
    tool: str
    summary: str


class ChatResponse(BaseModel):
    request_id: str
    route: Literal["ask", "act"]
    answer: str
    citations: list[Citation] = []
    abstain: bool = False
    cached: bool = False
    pending_action: PendingOut | None = None


class FeedbackRequest(BaseModel):
    request_id: str = Field(pattern=r"^[0-9a-f]{32}$")  # ids we issue; no free text into logs
    rating: Literal[1, -1]
    comment: str | None = Field(default=None, max_length=2000)


@app.get("/health")
def health(conn: psycopg.Connection = Depends(get_conn)) -> dict:
    conn.execute("SELECT 1")
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(
    req: ChatRequest,
    user: User = Depends(current_user),
    services: Services = Depends(get_services),
    conn: psycopg.Connection = Depends(get_conn),
) -> ChatResponse:
    s, llm = services.settings, services.llm
    request_id = uuid.uuid4().hex
    with trace(s.trace_path, request_id, user.user_id, req.message) as t:
        r, route_usage = route(req.message, llm, s.llm_small_model)
        t.span("route", usage=route_usage, result=r)
        t.set(route=r)

        if r == "act":
            out = run_agent(conn, user.user_id, req.message, llm, s.llm_model)
            for i, u in enumerate(out.usage, 1):
                t.span(f"agent_step_{i}", usage=u)
            pending = out.pending_action
            t.set(agent_steps=out.steps, pending_tool=pending.tool if pending else None)
            return ChatResponse(
                request_id=request_id, route=r, answer=out.message,
                pending_action=PendingOut(id=pending.id, tool=pending.tool, summary=pending.summary)
                if pending else None,
            )

        start = time.perf_counter()
        res = answer_question(conn, req.message, user.groups, services.embedder, services.reranker, llm,
                              model=s.llm_model, small_model=s.llm_small_model,
                              route_threshold=s.route_threshold, use_cache=s.cache_enabled)
        ans = res.answer
        t.span("rag", usage=ans.usage, total_ms=round((time.perf_counter() - start) * 1000, 1),
               hits=len(res.hits), cached=res.cached)
        t.set(prompt_version=ans.prompt_version, model=ans.model, abstain=ans.abstain, cached=res.cached,
              cited_docs=sorted({c.chunk_id.rsplit(":", 1)[0] for c in ans.citations}))
        return ChatResponse(request_id=request_id, route=r, answer=ans.answer, citations=ans.citations,
                            abstain=ans.abstain, cached=res.cached)


@app.post("/confirm/{action_id}")
def confirm(
    action_id: str,
    user: User = Depends(current_user),
    conn: psycopg.Connection = Depends(get_conn),
) -> dict:
    try:
        return {"status": "done", "result": confirm_action(conn, user.user_id, action_id)}
    except NotFound:
        raise HTTPException(status_code=404, detail="No such pending action") from None
    except AlreadyDone:
        raise HTTPException(status_code=409, detail="Action already confirmed") from None
    except ToolError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


@app.post("/feedback", status_code=204)
def feedback(
    req: FeedbackRequest,
    user: User = Depends(current_user),
    services: Services = Depends(get_services),
) -> None:
    path = services.settings.feedback_path
    append_jsonl(path, {"ts": datetime.now(timezone.utc).isoformat(), "request_id": req.request_id,
                        "user_id": user.user_id, "rating": req.rating, "comment": redact(req.comment)})
