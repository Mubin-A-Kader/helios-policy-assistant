import json
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from policyassist.api import Services, app, get_services
from policyassist.config import get_settings
from policyassist.ingest.embed import FakeEmbedder
from policyassist.ingest.pipeline import ingest
from policyassist.llm import FakeLLM, LLMResult
from policyassist.retrieval.rerank import IdentityReranker
from policyassist.users import seed_balances
from scripts import build_corpus

pytestmark = pytest.mark.integration

ASK = '{"route": "ask"}'
ACT = '{"route": "act"}'
GOOD = '{"answer": "25 days.", "citations": ["S1"], "abstain": false}'
MONDAY = date.today() + timedelta(days=7 - date.today().weekday() + 56)


@pytest.fixture
def env(db, test_db_url, tmp_path):
    """API wired to the test DB, fake models and a temp trace dir. Returns (client, set_replies, paths)."""
    build_corpus.main(out_dir=tmp_path / "pdf")
    ingest(sorted((tmp_path / "pdf").glob("*.pdf")), db, FakeEmbedder(), build_corpus.load_acl())
    seed_balances(db)
    settings = get_settings().model_copy(update={
        "trace_path": str(tmp_path / "traces.jsonl"), "feedback_path": str(tmp_path / "feedback.jsonl")})
    services = Services(settings=settings, llm=FakeLLM([]), embedder=FakeEmbedder(),
                        reranker=IdentityReranker(), database_url=test_db_url)
    app.dependency_overrides[get_services] = lambda: services

    def replies(*r):
        services.llm = FakeLLM(list(r))

    yield TestClient(app), replies, settings
    app.dependency_overrides.clear()


def _traces(settings):
    with open(settings.trace_path) as f:
        return [json.loads(line) for line in f]


def test_chat_unknown_user_401(env):
    client, _, _ = env
    assert client.post("/chat", json={"message": "hi"}).status_code == 401
    assert client.post("/chat", json={"message": "hi"}, headers={"X-User": "mallory"}).status_code == 401


def test_chat_rejects_empty_and_huge_messages(env):
    client, _, _ = env
    h = {"X-User": "alice"}
    assert client.post("/chat", json={"message": ""}, headers=h).status_code == 422
    assert client.post("/chat", json={"message": "x" * 2001}, headers=h).status_code == 422


def test_chat_answers_with_citations(env):
    client, replies, _ = env
    replies(ASK, GOOD)
    r = client.post("/chat", json={"message": "How many annual leave days?"}, headers={"X-User": "alice"})
    body = r.json()
    assert r.status_code == 200 and body["route"] == "ask" and body["answer"] == "25 days."
    assert body["citations"] and not body["abstain"]


def test_chat_writes_trace_line(env):
    client, replies, settings = env
    replies(ASK, GOOD)
    client.post("/chat", json={"message": "I'm jane@helios.com, how many leave days?"}, headers={"X-User": "alice"})
    lines = _traces(settings)
    assert len(lines) == 1
    t = lines[0]
    assert "jane@helios.com" not in json.dumps(t) and "[EMAIL]" in t["question"]
    assert t["route"] == "ask" and t["prompt_version"] == "answer_v2"
    assert [s["name"] for s in t["spans"]] == ["route", "rag"] and "total_cost_usd" in t
    assert "input_tokens" in t["spans"][0]  # router usage is recorded, not just the answer


def test_act_then_confirm_then_confirm_again(env):
    client, replies, _ = env
    call = LLMResult(text="", model="m", tool_calls=[{"id": "c1", "name": "file_leave_request", "arguments": {
        "start_date": MONDAY.isoformat(), "end_date": (MONDAY + timedelta(2)).isoformat(), "reason": "trip"}}])
    replies(ACT, call)
    h = {"X-User": "alice"}
    body = client.post("/chat", json={"message": "book leave"}, headers=h).json()
    action = body["pending_action"]
    assert body["route"] == "act" and action["tool"] == "file_leave_request"

    assert client.post(f"/confirm/{action['id']}", headers={"X-User": "bob"}).status_code == 404
    ok = client.post(f"/confirm/{action['id']}", headers=h)
    assert ok.status_code == 200 and ok.json()["result"]["leave_days_remaining"] == 11
    assert client.post(f"/confirm/{action['id']}", headers=h).status_code == 409
    assert client.post("/confirm/not-a-uuid", headers=h).status_code == 404


def test_feedback_is_recorded_and_redacted(env):
    client, _, settings = env
    r = client.post("/feedback", json={"request_id": "a" * 32, "rating": -1, "comment": "wrong, mail me a@b.com"},
                    headers={"X-User": "alice"})
    assert r.status_code == 204
    line = json.loads(open(settings.feedback_path).read())
    assert line["rating"] == -1 and "a@b.com" not in line["comment"]
    bad = client.post("/feedback", json={"request_id": "a" * 32, "rating": 5}, headers={"X-User": "alice"})
    assert bad.status_code == 422
    free_text = client.post("/feedback", json={"request_id": "call me at 555 0134 5678", "rating": 1},
                            headers={"X-User": "alice"})
    assert free_text.status_code == 422


def test_health(env):
    client, _, _ = env
    assert client.get("/health").json() == {"status": "ok"}


def test_header_auth_refused_outside_dev(env):
    client, _, settings = env
    services = app.dependency_overrides[get_services]()
    services.settings = settings.model_copy(update={"app_env": "prod"})
    assert client.post("/chat", json={"message": "hi"}, headers={"X-User": "alice"}).status_code == 401
