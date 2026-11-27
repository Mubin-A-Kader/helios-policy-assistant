from policyassist.retrieval.fuse import rrf_fuse
from policyassist.retrieval.search import Hit


def _h(cid: str, score: float = 0.0) -> Hit:
    return Hit(chunk_id=cid, doc_id=cid.split(":")[0], doc_title="T", section="S", text=cid, score=score)


def test_rrf_prefers_items_in_both_lists():
    vector = [_h("a:0"), _h("b:0"), _h("c:0")]
    keyword = [_h("c:0"), _h("d:0"), _h("b:0")]
    fused = rrf_fuse([vector, keyword])
    # b and c appear in both lists, so they beat a and d which appear once
    assert {h.chunk_id for h in fused[:2]} == {"b:0", "c:0"}


def test_rrf_dedupes_and_keeps_all_items():
    fused = rrf_fuse([[_h("a:0"), _h("b:0")], [_h("a:0")]])
    assert [h.chunk_id for h in fused] == ["a:0", "b:0"]


def test_rrf_ignores_raw_score_scale():
    # cosine (0..1) and ts_rank (tiny) can't be compared; only rank should matter
    fused = rrf_fuse([[_h("a:0", 0.9)], [_h("b:0", 0.0001)]])
    assert fused[0].score == fused[1].score


def test_rrf_empty_lists():
    assert rrf_fuse([[], []]) == []
