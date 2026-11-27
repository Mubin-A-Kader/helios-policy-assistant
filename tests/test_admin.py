import pytest
from fastapi.testclient import TestClient

from policyassist.api import Services, app, get_services
from policyassist.config import get_settings
from policyassist.ingest.embed import FakeEmbedder
from policyassist.ingest.pipeline import ingest
from policyassist.llm import FakeLLM
from policyassist.retrieval.rerank import IdentityReranker
from policyassist.retrieval.search import keyword_search
from scripts import build_corpus

pytestmark = pytest.mark.integration

ADMIN = {"X-User": "hana"}
POLICY_MD = b"""# Parking Policy

Owner: Facilities.

## Visitor Parking

Visitors may park in bays 40 to 55 for up to 4 hours. Register the number plate at reception.
"""


@pytest.fixture
def admin_env(db, test_db_url, tmp_path):
    settings = get_settings().model_copy(update={
        "storage_dir": str(tmp_path / "storage"), "trace_path": str(tmp_path / "t.jsonl"), "max_upload_mb": 1})
    services = Services(settings=settings, llm=FakeLLM([]), embedder=FakeEmbedder(),
                        reranker=IdentityReranker(), database_url=test_db_url)
    app.dependency_overrides[get_services] = lambda: services
    yield TestClient(app), db, tmp_path / "storage"
    app.dependency_overrides.clear()


def _upload(client, name="parking-policy.md", data=POLICY_MD, groups="all", headers=ADMIN):
    return client.post("/admin/documents", files={"file": (name, data)}, data={"groups": groups}, headers=headers)


def _doc(client, doc_id):
    return next((d for d in client.get("/admin/documents", headers=ADMIN).json() if d["doc_id"] == doc_id), None)


def test_employee_gets_403(admin_env):
    client, _, _ = admin_env
    assert _upload(client, headers={"X-User": "alice"}).status_code == 403
    assert client.get("/admin/documents", headers={"X-User": "bob"}).status_code == 403  # managers aren't admins
    assert client.get("/admin/documents").status_code == 401


def test_rejects_exe_and_oversize(admin_env):
    client, _, storage = admin_env
    assert _upload(client, name="tool.exe", data=b"MZ...").status_code == 400
    assert _upload(client, name="big.md", data=b"a" * (1024 * 1024 + 1)).status_code == 413
    assert not storage.exists() or not any(storage.iterdir())


def test_rejects_fake_pdf_and_bad_groups(admin_env):
    client, _, _ = admin_env
    assert _upload(client, name="evil.pdf", data=b"<script>not a pdf</script>").status_code == 400
    assert _upload(client, groups=" , ").status_code == 400
    assert _upload(client, groups="all,'; DROP TABLE x").status_code == 400


def test_filename_traversal_sanitised(admin_env):
    client, _, storage = admin_env
    r = _upload(client, name="../../etc/Parking Policy 2027.MD")
    assert r.status_code == 202 and r.json()["doc_id"] == "parking-policy-2027"
    assert sorted(p.name for p in storage.iterdir() if p.is_file()) == ["parking-policy-2027.md"]


def test_upload_then_ready_and_searchable(admin_env):
    client, db, _ = admin_env
    r = _upload(client, groups="all")
    assert r.status_code == 202 and r.json()["status"] == "queued"
    doc = _doc(client, "parking-policy")  # TestClient runs background tasks before returning
    assert doc["status"] == "ready" and doc["chunks"] >= 1 and doc["source"] == "upload"
    assert keyword_search(db, "visitor parking bays", ["all"], k=3)[0].doc_id == "parking-policy"


def test_upload_restricted_group_hidden_from_employees(admin_env):
    client, db, _ = admin_env
    _upload(client, groups="hr")
    assert all(h.doc_id != "parking-policy" for h in keyword_search(db, "visitor parking bays", ["all"], k=5))
    assert keyword_search(db, "visitor parking bays", ["all", "hr"], k=3)[0].doc_id == "parking-policy"


def test_patch_groups_revokes_instantly(admin_env):
    client, db, _ = admin_env
    _upload(client, groups="all")
    r = client.patch("/admin/documents/parking-policy", json={"groups": ["hr"]}, headers=ADMIN)
    assert r.status_code == 200
    assert all(h.doc_id != "parking-policy" for h in keyword_search(db, "visitor parking bays", ["all"], k=5))
    assert client.patch("/admin/documents/nope", json={"groups": ["hr"]}, headers=ADMIN).status_code == 404
    assert client.patch("/admin/documents/parking-policy", json={"groups": []}, headers=ADMIN).status_code == 400


def test_empty_file_marked_failed(admin_env):
    client, _, _ = admin_env
    _upload(client, name="blank.md", data=b"   \n")
    doc = _doc(client, "blank")
    assert doc["status"] == "failed" and "No text" in doc["error"]


def test_delete_removes_row_and_file(admin_env):
    client, _, storage = admin_env
    _upload(client)
    assert client.delete("/admin/documents/parking-policy", headers=ADMIN).status_code == 204
    assert _doc(client, "parking-policy") is None and not any(p.is_file() for p in storage.iterdir())
    assert client.delete("/admin/documents/parking-policy", headers=ADMIN).status_code == 404


def test_corpus_docs_protected_and_uploads_survive_corpus_prune(admin_env, tmp_path):
    client, db, _ = admin_env
    build_corpus.main(out_dir=tmp_path / "pdf")
    pdfs = sorted((tmp_path / "pdf").glob("*.pdf"))
    ingest(pdfs, db, FakeEmbedder(), build_corpus.load_acl())
    assert _upload(client, name="leave-policy.md").status_code == 409  # can't shadow a corpus policy
    assert client.patch("/admin/documents/leave-policy", json={"groups": ["hr"]}, headers=ADMIN).status_code == 409
    assert client.delete("/admin/documents/leave-policy", headers=ADMIN).status_code == 409
    assert _doc(client, "leave-policy")["groups"] == ["all"]

    _upload(client)
    stats = ingest(pdfs, db, FakeEmbedder(), build_corpus.load_acl(), prune=True)  # CLI re-run
    assert stats.pruned == [] and _doc(client, "parking-policy")["status"] == "ready"


def test_patch_while_queued_is_not_reverted_by_ingest(admin_env, monkeypatch):
    """Upload as 'all', change to 'hr' before indexing runs: the doc must stay hr-only."""
    import policyassist.admin as admin

    queued = []
    monkeypatch.setattr(admin, "_ingest_upload", lambda *a: queued.append(a))  # hold the background task
    client, db, _ = admin_env
    _upload(client, groups="all")
    assert client.patch("/admin/documents/parking-policy", json={"groups": ["hr"]}, headers=ADMIN).status_code == 200
    monkeypatch.undo()
    admin._ingest_upload(*queued[0])  # now indexing runs
    doc = _doc(client, "parking-policy")
    assert doc["status"] == "ready" and doc["groups"] == ["hr"]
    assert all(h.doc_id != "parking-policy" for h in keyword_search(db, "visitor parking bays", ["all"], k=5))


def test_reupload_keeps_admin_groups(admin_env):
    client, _, _ = admin_env
    _upload(client, groups="all")
    client.patch("/admin/documents/parking-policy", json={"groups": ["hr"]}, headers=ADMIN)
    _upload(client, data=POLICY_MD + b"\nUpdated.\n", groups="hr")
    assert _doc(client, "parking-policy")["groups"] == ["hr"]


def test_deleted_while_queued_is_discarded(admin_env, monkeypatch):
    import policyassist.admin as admin

    queued = []
    monkeypatch.setattr(admin, "_ingest_upload", lambda *a: queued.append(a))
    client, _, storage = admin_env
    _upload(client)
    assert client.delete("/admin/documents/parking-policy", headers=ADMIN).status_code == 204
    monkeypatch.undo()
    admin._ingest_upload(*queued[0])
    assert _doc(client, "parking-policy") is None
    assert not any(p.is_file() for p in storage.rglob("*"))


def test_corpus_ingest_refuses_doc_owned_by_upload(admin_env, tmp_path):
    client, db, _ = admin_env
    _upload(client, name="leave-policy.md")  # no corpus doc yet, so the upload is accepted
    build_corpus.main(out_dir=tmp_path / "pdf")
    with pytest.raises(ValueError, match="managed as 'upload'"):
        ingest([tmp_path / "pdf" / "leave-policy.pdf"], db, FakeEmbedder(), build_corpus.load_acl())
