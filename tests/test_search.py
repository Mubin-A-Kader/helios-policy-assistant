import pytest

from policyassist.ingest.embed import FakeEmbedder
from policyassist.ingest.pipeline import ingest
from policyassist.retrieval.rerank import IdentityReranker
from policyassist.retrieval.search import keyword_search, retrieve
from scripts import build_corpus

pytestmark = pytest.mark.integration

RESTRICTED = "manager-compensation-guidelines"


@pytest.fixture
def corpus(db, tmp_path):
    build_corpus.main(out_dir=tmp_path)
    acl = build_corpus.load_acl()
    ingest(sorted(tmp_path.glob("*.pdf")), db, FakeEmbedder(), acl)
    return db


def _retrieve(db, query, groups, mode="hybrid", top_n=5):
    return retrieve(db, query, groups, FakeEmbedder(), IdentityReranker(), mode=mode, top_n=top_n)


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_acl_hides_restricted_doc(corpus, mode):
    employee = _retrieve(corpus, "manager salary band promotion bonus", ["all"], mode, top_n=20)
    assert employee and all(h.doc_id != RESTRICTED for h in employee)
    manager = _retrieve(corpus, "manager salary band promotion bonus", ["all", "managers"], mode, top_n=20)
    assert any(h.doc_id == RESTRICTED for h in manager)


def test_acl_revocation_is_instant(corpus):
    corpus.execute("UPDATE documents SET groups = '{hr}' WHERE doc_id = 'leave-policy'")
    hits = _retrieve(corpus, "annual leave carry over days", ["all"], top_n=20)
    assert all(h.doc_id != "leave-policy" for h in hits)


def test_docs_not_ready_are_hidden(corpus):
    corpus.execute("UPDATE documents SET status = 'indexing' WHERE doc_id = 'leave-policy'")
    hits = _retrieve(corpus, "annual leave carry over days", ["all"], top_n=20)
    assert all(h.doc_id != "leave-policy" for h in hits)


def test_keyword_search_finds_exact_term(corpus):
    hits = keyword_search(corpus, "Zurich hotel limit", ["all"], k=5)
    assert hits[0].doc_id == "expenses-travel"


def test_keyword_search_matches_any_term_not_all(corpus):
    # natural questions contain words no chunk has ("I", "get"); OR-matching keeps recall
    hits = keyword_search(corpus, "how many sick days do I get", ["all"], k=5)
    assert any(h.section == "Sick Leave" for h in hits)


def test_keyword_search_handles_punctuation_only_query(corpus):
    assert keyword_search(corpus, "?!", ["all"], k=5) == []


def test_hybrid_returns_top_n_unique(corpus):
    hits = _retrieve(corpus, "travel hotel flights", ["all"], top_n=5)
    assert len(hits) == 5 and len({h.chunk_id for h in hits}) == 5


def test_user_with_no_matching_group_gets_nothing(corpus):
    assert _retrieve(corpus, "annual leave", ["contractors"]) == []
