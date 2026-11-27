import pytest

from policyassist.cache import cache_key, choose_model
from policyassist.ingest.embed import FakeEmbedder
from policyassist.ingest.pipeline import ingest
from policyassist.llm import FakeLLM
from policyassist.rag import answer_question
from policyassist.retrieval.rerank import IdentityReranker
from policyassist.retrieval.search import Hit
from scripts import build_corpus

GOOD = '{"answer": "25 days.", "citations": ["S1"], "abstain": false}'
ABSTAIN = '{"answer": "", "citations": [], "abstain": true}'


def _hit(doc_id, score):
    return Hit(chunk_id=f"{doc_id}:0", doc_id=doc_id, doc_title=doc_id, section="s", text="t", score=score)


# --- pure unit tests -------------------------------------------------------

def test_cache_key_differs_by_groups():
    assert cache_key("q", ["all"], "v1") != cache_key("q", ["all", "managers"], "v1")


def test_cache_key_ignores_group_order():
    assert cache_key("q", ["managers", "all"], "v1") == cache_key("q", ["all", "managers"], "v1")


def test_cache_key_normalizes_whitespace_case():
    assert cache_key("How many  days?", ["all"], "v1") == cache_key("  how many days? ", ["all"], "v1")


def test_cache_key_differs_by_prompt_and_corpus():
    base = cache_key("q", ["all"], "v1", "c1")
    assert base != cache_key("q", ["all"], "v2", "c1")
    assert base != cache_key("q", ["all"], "v1", "c2")


def test_choose_model_small_when_confident():
    assert choose_model([_hit("a", 6.0), _hit("a", 2.0)], "big", "small", 4.0) == "small"


def test_choose_model_large_when_unsure_or_multi_doc():
    assert choose_model([_hit("a", 1.0), _hit("a", 0.5)], "big", "small", 4.0) == "big"
    assert choose_model([_hit("a", 6.0), _hit("b", 5.5)], "big", "small", 4.0) == "big"
    assert choose_model([], "big", "small", 4.0) == "big"


# --- integration: cache through the real answer path -----------------------

@pytest.fixture
def corpus(db, tmp_path):
    build_corpus.main(out_dir=tmp_path)
    ingest(sorted(tmp_path.glob("*.pdf")), db, FakeEmbedder(), build_corpus.load_acl())
    return db


def _ask(db, llm, question="annual leave days per year", groups=("all",)):
    return answer_question(db, question, list(groups), FakeEmbedder(), IdentityReranker(), llm,
                           model="m", use_cache=True)


@pytest.mark.integration
def test_second_identical_question_skips_llm(corpus):
    llm = FakeLLM([GOOD])  # only one reply queued: a second LLM call would raise
    first, second = _ask(corpus, llm), _ask(corpus, llm)
    assert not first.cached and second.cached
    assert second.answer.answer == "25 days." and second.hits == first.hits
    assert len(llm.calls) == 1


@pytest.mark.integration
def test_abstentions_are_not_cached(corpus):
    llm = FakeLLM([ABSTAIN, GOOD])
    assert _ask(corpus, llm).answer.abstain
    assert not _ask(corpus, llm).cached


@pytest.mark.integration
def test_acl_change_invalidates_cache(corpus):
    llm = FakeLLM([GOOD, GOOD])
    _ask(corpus, llm)
    corpus.execute("UPDATE documents SET groups = '{hr}' WHERE doc_id = 'leave-policy'")
    after = _ask(corpus, llm)
    assert not after.cached
    assert all(h.doc_id != "leave-policy" for h in after.hits)


@pytest.mark.integration
def test_cache_is_per_permission_set(corpus):
    llm = FakeLLM([GOOD, GOOD])
    _ask(corpus, llm, groups=("all", "managers"))
    assert not _ask(corpus, llm, groups=("all",)).cached
