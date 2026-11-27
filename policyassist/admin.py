"""Admin document management: upload, list, change permissions, delete.

Flow for an upload (stand-in for S3 + a job queue):
  validate → save to storage/ → documents row 'queued' → 202 → background ingest
  → 'indexing' → 'ready' (searchable) or 'failed' (error shown in the admin page).

Uploads are the trust boundary for the whole assistant: whatever lands here is
quoted to employees as policy. So only admins may upload, and files are checked
by content, not just by extension.
"""

import re
import uuid
from contextlib import contextmanager
from pathlib import Path

import psycopg
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, field_validator

from policyassist.db import connect
from policyassist.deps import Services, get_conn, get_services, logger, require_admin

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])

ALLOWED = {".pdf", ".md"}
GROUP_RE = re.compile(r"^[a-z0-9_-]{1,32}$")


def sanitise_doc_id(filename: str) -> str:
    """'../../Leave Policy 2027.PDF' -> 'leave-policy-2027'. Only [a-z0-9-], so the
    id is safe as a file name and can't climb out of the storage folder."""
    stem = Path(filename.replace("\\", "/")).name.rsplit(".", 1)[0].lower()
    doc_id = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")[:64].strip("-")
    if not doc_id:
        raise HTTPException(status_code=400, detail="File name has no usable characters")
    return doc_id


def parse_groups(raw: str | list[str]) -> list[str]:
    items = raw.split(",") if isinstance(raw, str) else raw
    groups = sorted({g.strip().lower() for g in items if g.strip()})
    if not groups:
        raise HTTPException(status_code=400, detail="At least one group is required")
    bad = [g for g in groups if not GROUP_RE.match(g)]
    if bad:
        raise HTTPException(status_code=400, detail=f"Invalid group names: {bad}")
    return groups


def _check_content(ext: str, data: bytes) -> None:
    if ext == ".pdf" and not data.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Not a PDF file")
    if ext == ".md":
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(status_code=400, detail="Markdown must be UTF-8 text") from None


@contextmanager
def doc_lock(conn: psycopg.Connection, doc_id: str):
    """Postgres advisory lock per document: upload-ingest, re-upload and delete of the
    same document run one at a time, even across API worker processes."""
    conn.execute("SELECT pg_advisory_lock(hashtext(%s))", (doc_id,))
    try:
        yield
    finally:
        conn.execute("SELECT pg_advisory_unlock(hashtext(%s))", (doc_id,))


def _ingest_upload(services: Services, staged: Path, doc_id: str, ext: str) -> None:
    """Runs after the response is sent. Errors end up in documents.status/error, never lost.

    The upload was written to a staging name, so a second upload of the same document
    can't overwrite the file while this task is still reading it.
    """
    from policyassist.ingest.pipeline import ingest

    storage = Path(services.settings.storage_dir)
    conn = connect(services.database_url)
    try:
        with doc_lock(conn, doc_id):
            row = conn.execute("SELECT groups FROM documents WHERE doc_id = %s", (doc_id,)).fetchone()
            if row is None:  # deleted while queued
                staged.unlink(missing_ok=True)
                return
            for old in storage.glob(f"{doc_id}.*"):  # a new version may switch between .md and .pdf
                old.unlink()
            final = storage / f"{doc_id}{ext}"
            staged.replace(final)
            # groups come from the row (the admin's latest choice), not from upload time
            ingest([final], conn, services.embedder, {doc_id: row[0]}, source="upload")
    except Exception:
        logger.exception("Ingest failed for %s", doc_id)  # pipeline already marked the row failed
    finally:
        conn.close()


@router.post("/documents", status_code=202)
async def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    groups: str = Form(...),
    services: Services = Depends(get_services),
    conn: psycopg.Connection = Depends(get_conn),
) -> dict:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(status_code=400, detail=f"Only {sorted(ALLOWED)} files are accepted")
    limit = services.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)  # never read more than the limit into memory
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"File is larger than {services.settings.max_upload_mb} MB")
    _check_content(ext, data)
    doc_id, group_list = sanitise_doc_id(file.filename), parse_groups(groups)

    existing = conn.execute("SELECT source FROM documents WHERE doc_id = %s", (doc_id,)).fetchone()
    if existing and existing[0] != "upload":
        raise HTTPException(status_code=409, detail=f"'{doc_id}' is managed by the corpus folder; rename the file")

    incoming = Path(services.settings.storage_dir) / ".incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    staged = incoming / f"{doc_id}.{uuid.uuid4().hex}{ext}"
    staged.write_bytes(data)

    conn.execute(
        "INSERT INTO documents (doc_id, groups, status, source) VALUES (%s, %s, 'queued', 'upload') "
        "ON CONFLICT (doc_id) DO UPDATE SET groups = EXCLUDED.groups, updated_at = now(), "
        "status = CASE WHEN documents.status = 'ready' THEN 'ready' ELSE 'queued' END",
        (doc_id, group_list),
    )
    background.add_task(_ingest_upload, services, staged, doc_id, ext)
    return {"doc_id": doc_id, "status": "queued", "groups": group_list}


@router.get("/documents")
def list_documents(conn: psycopg.Connection = Depends(get_conn)) -> list[dict]:
    rows = conn.execute(
        "SELECT d.doc_id, d.title, d.groups, d.status, d.source, d.error, d.indexed_at, d.updated_at, "
        "count(c.id) AS chunks FROM documents d LEFT JOIN chunks c ON c.doc_id = d.doc_id "
        "GROUP BY d.doc_id ORDER BY d.updated_at DESC"
    ).fetchall()
    cols = ["doc_id", "title", "groups", "status", "source", "error", "indexed_at", "updated_at", "chunks"]
    return [dict(zip(cols, r)) for r in rows]


class GroupsUpdate(BaseModel):
    groups: list[str]

    @field_validator("groups")
    @classmethod
    def _valid(cls, v: list[str]) -> list[str]:
        return parse_groups(v)


@router.patch("/documents/{doc_id}")
def update_groups(doc_id: str, body: GroupsUpdate, conn: psycopg.Connection = Depends(get_conn)) -> dict:
    """Takes effect on the very next search: retrieval reads groups from this row.

    Corpus documents take their access from corpus/acl.yaml; an edit here would be
    silently reverted by the next ingest, so it is refused instead.
    """
    row = conn.execute("SELECT source FROM documents WHERE doc_id = %s", (doc_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="No such document")
    if row[0] != "upload":
        raise HTTPException(status_code=409, detail="Managed by corpus/acl.yaml; change access there and re-ingest")
    conn.execute("UPDATE documents SET groups = %s, updated_at = now() WHERE doc_id = %s", (body.groups, doc_id))
    return {"doc_id": doc_id, "groups": body.groups}


@router.delete("/documents/{doc_id}", status_code=204)
def delete_document(
    doc_id: str,
    services: Services = Depends(get_services),
    conn: psycopg.Connection = Depends(get_conn),
) -> None:
    with doc_lock(conn, doc_id):  # waits for an in-flight ingest of this document to finish
        row = conn.execute("SELECT source FROM documents WHERE doc_id = %s", (doc_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="No such document")
        if row[0] != "upload":
            raise HTTPException(status_code=409, detail="Managed by corpus/; remove the file there and re-ingest")
        conn.execute("DELETE FROM documents WHERE doc_id = %s", (doc_id,))
        for f in Path(services.settings.storage_dir).glob(f"{sanitise_doc_id(doc_id)}.*"):
            f.unlink()
