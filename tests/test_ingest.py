import shutil

import pytest

from policyassist.ingest.embed import FakeEmbedder
from policyassist.ingest.pipeline import MissingACLError, ingest
from scripts import build_corpus

pytestmark = pytest.mark.integration

ACL = {"leave-policy": ["all"], "manager-compensation-guidelines": ["managers"]}


@pytest.fixture
def pdfs(tmp_path):
    build_corpus.main(out_dir=tmp_path)
    keep = [tmp_path / "leave-policy.pdf", tmp_path / "manager-compensation-guidelines.pdf"]
    return keep


def _count(db, doc_id=None):
    if doc_id:
        return db.execute("SELECT count(*) FROM chunks WHERE doc_id = %s", (doc_id,)).fetchone()[0]
    return db.execute("SELECT count(*) FROM chunks").fetchone()[0]


def test_ingest_stores_chunks_with_acl_groups(db, pdfs):
    stats = ingest(pdfs, db, FakeEmbedder(), ACL)
    assert stats.added > 0 and stats.skipped == 0
    groups = db.execute(
        "SELECT DISTINCT groups FROM chunks WHERE doc_id = 'manager-compensation-guidelines'"
    ).fetchall()
    assert groups == [(["managers"],)]


def test_reingest_is_idempotent(db, pdfs):
    ingest(pdfs, db, FakeEmbedder(), ACL)
    before = _count(db)
    stats = ingest(pdfs, db, FakeEmbedder(), ACL)
    assert stats.added == 0 and stats.skipped == 2 and stats.deleted == 0
    assert _count(db) == before


def test_changed_file_replaces_chunks(db, pdfs, tmp_path):
    ingest(pdfs, db, FakeEmbedder(), ACL)
    old = _count(db, "leave-policy")
    # overwrite leave-policy.pdf with different content but keep its doc_id
    shutil.copy(pdfs[1], pdfs[0])
    stats = ingest(pdfs, db, FakeEmbedder(), ACL)
    assert stats.deleted == old and stats.skipped == 1
    text = " ".join(r[0] for r in db.execute("SELECT text FROM chunks WHERE doc_id = 'leave-policy'"))
    assert "Salary Bands" in text and "Annual Leave" not in text


def test_doc_missing_from_acl_fails_closed(db, pdfs):
    # a new doc with no ACL entry must not silently become visible to everyone
    with pytest.raises(MissingACLError, match="manager-compensation-guidelines"):
        ingest(pdfs, db, FakeEmbedder(), acl={"leave-policy": ["all"]})
    assert _count(db) == 0  # nothing written, not even the docs that had an entry
