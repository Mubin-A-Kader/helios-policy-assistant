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
    return [tmp_path / "leave-policy.pdf", tmp_path / "manager-compensation-guidelines.pdf"]


def _count(db, doc_id=None):
    if doc_id:
        return db.execute("SELECT count(*) FROM chunks WHERE doc_id = %s", (doc_id,)).fetchone()[0]
    return db.execute("SELECT count(*) FROM chunks").fetchone()[0]


def _doc(db, doc_id):
    return db.execute(
        "SELECT title, groups, status, error FROM documents WHERE doc_id = %s", (doc_id,)
    ).fetchone()


def test_ingest_registers_documents_as_ready(db, pdfs):
    stats = ingest(pdfs, db, FakeEmbedder(), ACL)
    assert stats.added > 0 and stats.skipped == 0
    assert _doc(db, "manager-compensation-guidelines") == (
        "Manager Compensation Guidelines", ["managers"], "ready", None
    )


def test_reingest_is_idempotent(db, pdfs):
    ingest(pdfs, db, FakeEmbedder(), ACL)
    before = _count(db)
    stats = ingest(pdfs, db, FakeEmbedder(), ACL)
    assert stats.added == 0 and stats.skipped == 2 and stats.deleted == 0
    assert _count(db) == before


def test_acl_change_updates_groups_without_reembedding(db, pdfs):
    ingest(pdfs, db, FakeEmbedder(), ACL)
    stats = ingest(pdfs, db, FakeEmbedder(), {**ACL, "leave-policy": ["managers"]})
    assert _doc(db, "leave-policy")[1] == ["managers"]
    assert stats.acl_updated == ["leave-policy"]
    assert stats.added == 0 and stats.skipped == 2  # permissions changed, content not re-embedded


def test_pipeline_version_bump_reindexes(db, pdfs, monkeypatch):
    from policyassist.ingest import pipeline

    ingest(pdfs, db, FakeEmbedder(), ACL)
    monkeypatch.setattr(pipeline, "PIPELINE_VERSION", "test-bump")
    stats = ingest(pdfs, db, FakeEmbedder(), ACL)
    assert stats.skipped == 0 and stats.added > 0


def test_changed_file_replaces_chunks(db, pdfs):
    ingest(pdfs, db, FakeEmbedder(), ACL)
    old = _count(db, "leave-policy")
    shutil.copy(pdfs[1], pdfs[0])  # new content, same doc_id
    stats = ingest(pdfs, db, FakeEmbedder(), ACL)
    assert stats.deleted == old and stats.skipped == 1
    text = " ".join(r[0] for r in db.execute("SELECT text FROM chunks WHERE doc_id = 'leave-policy'"))
    assert "Salary Bands" in text and "Annual Leave" not in text


@pytest.mark.parametrize("bad", ["all", [], [""], [1]])
def test_malformed_acl_value_rejected(db, pdfs, bad):
    with pytest.raises(MissingACLError):
        ingest(pdfs[:1], db, FakeEmbedder(), {"leave-policy": bad})


def test_duplicate_doc_ids_rejected(db, pdfs, tmp_path):
    md = tmp_path / "md"
    md.mkdir()
    (md / "leave-policy.md").write_text("# Leave\n\n## Annual\n\nSome text here.\n")
    with pytest.raises(ValueError, match="leave-policy"):
        ingest([pdfs[0], md / "leave-policy.md"], db, FakeEmbedder(), ACL)
    assert _count(db) == 0


def test_doc_with_no_text_marked_failed(db, tmp_path):
    blank = tmp_path / "blank.md"
    blank.write_text("# Blank\n")
    stats = ingest([blank], db, FakeEmbedder(), {"blank": ["all"]})
    assert stats.empty == ["blank"] and stats.added == 0
    assert _doc(db, "blank")[2:] == ("failed", "No text could be extracted (scanned PDF?)")


def test_first_index_crash_marks_failed(db, pdfs):
    class Broken(FakeEmbedder):
        def embed(self, texts):
            raise RuntimeError("model unavailable")

    with pytest.raises(RuntimeError):
        ingest(pdfs[:1], db, Broken(), ACL)
    assert _doc(db, "leave-policy")[2] == "failed"


def test_reindex_crash_keeps_serving_old_version(db, pdfs):
    ingest(pdfs, db, FakeEmbedder(), ACL)
    old = _count(db, "leave-policy")
    shutil.copy(pdfs[1], pdfs[0])

    class Broken(FakeEmbedder):
        def embed(self, texts):
            raise RuntimeError("model unavailable")

    with pytest.raises(RuntimeError):
        ingest(pdfs[:1], db, Broken(), ACL)
    title, groups, status, error = _doc(db, "leave-policy")
    # old version keeps answering questions; the admin sees why the update didn't land
    assert status == "ready" and "model unavailable" in error
    assert _count(db, "leave-policy") == old


def test_prune_removes_docs_and_their_chunks(db, pdfs):
    ingest(pdfs, db, FakeEmbedder(), ACL)
    stats = ingest(pdfs[:1], db, FakeEmbedder(), ACL, prune=True)
    assert stats.pruned == ["manager-compensation-guidelines"]
    assert _doc(db, "manager-compensation-guidelines") is None
    assert _count(db, "manager-compensation-guidelines") == 0


def test_no_prune_by_default(db, pdfs):
    ingest(pdfs, db, FakeEmbedder(), ACL)
    ingest(pdfs[:1], db, FakeEmbedder(), ACL)
    assert _count(db, "manager-compensation-guidelines") > 0


def test_doc_missing_from_acl_fails_closed(db, pdfs):
    with pytest.raises(MissingACLError, match="manager-compensation-guidelines"):
        ingest(pdfs, db, FakeEmbedder(), acl={"leave-policy": ["all"]})
    assert _count(db) == 0
