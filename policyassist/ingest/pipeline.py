"""Ingest documents into Postgres, re-indexing only files that changed.

Usage: uv run python -m policyassist.ingest.pipeline corpus/pdf
"""

import hashlib
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from policyassist.ingest.chunk import chunk_sections
from policyassist.ingest.parse import parse_file


log = logging.getLogger(__name__)


class MissingACLError(ValueError):
    pass


@dataclass
class IngestStats:
    added: int = 0    # chunks inserted
    skipped: int = 0  # documents whose content was unchanged (not re-embedded)
    deleted: int = 0  # old chunks removed because their document changed
    acl_updated: list[str] = field(default_factory=list)  # docs whose groups changed (applied instantly)
    empty: list[str] = field(default_factory=list)        # docs that produced no text (e.g. scanned PDFs)
    pruned: list[str] = field(default_factory=list)       # docs removed because they're no longer in the input


# Bump when parsing or chunking logic changes, so every doc is re-indexed even if
# the files themselves didn't change.
PIPELINE_VERSION = "2"


def _file_hash(path: Path) -> str:
    return hashlib.sha256(PIPELINE_VERSION.encode() + path.read_bytes()).hexdigest()


def _valid_groups(value) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(g, str) and g for g in value)


def _validate(paths: list[Path], acl: dict) -> None:
    """Check inputs before writing anything, so a bad run changes nothing."""
    stems = [p.stem for p in paths]
    dupes = sorted({s for s in stems if stems.count(s) > 1})
    if dupes:
        raise ValueError(f"Two files map to the same doc_id: {', '.join(dupes)}. Rename one.")
    # Fail closed: an unlisted or malformed entry must never default to public.
    bad = sorted(s for s in stems if not _valid_groups((acl or {}).get(s)))
    if bad:
        raise MissingACLError(
            f"Missing or malformed ACL entry for: {', '.join(bad)}. "
            "Each doc needs a non-empty list of groups in corpus/acl.yaml."
        )


def ingest(
    paths: list[Path],
    conn: psycopg.Connection,
    embedder,
    acl: dict[str, list[str]],
    prune: bool = False,
    source: str = "corpus",
) -> IngestStats:
    paths = [Path(p) for p in paths]
    _validate(paths, acl)

    stats = IngestStats()
    for path in paths:
        _ingest_one(path, conn, embedder, acl[path.stem], stats, source)

    if prune:
        keep = [p.stem for p in paths]
        rows = conn.execute(
            "DELETE FROM documents WHERE source = %s AND NOT (doc_id = ANY(%s)) RETURNING doc_id", (source, keep)
        ).fetchall()  # chunks go with them via ON DELETE CASCADE; other sources are untouched
        stats.pruned = sorted(r[0] for r in rows)
    return stats


def _ingest_one(path: Path, conn: psycopg.Connection, embedder, groups: list[str], stats: IngestStats,
                source: str = "corpus") -> None:
    doc_id, file_hash = path.stem, _file_hash(path)
    row = conn.execute(
        "SELECT file_hash, groups, status, source FROM documents WHERE doc_id = %s", (doc_id,)
    ).fetchone()
    old_hash, old_groups, old_status, old_source = row if row else (None, None, None, None)

    if row and old_source != source:
        # one owner per document: the corpus folder or the admin page, never both
        raise ValueError(f"'{doc_id}' is managed as '{old_source}', not '{source}'; rename the file")
    # corpus: acl.yaml is the source of truth for groups. Uploads: the documents row is
    # (set by the admin page), so a re-index must never put old groups back.
    if row and old_groups != groups and source == "corpus":
        # permissions live only here, so this takes effect on the very next search
        conn.execute("UPDATE documents SET groups = %s, updated_at = now() WHERE doc_id = %s", (groups, doc_id))
        stats.acl_updated.append(doc_id)
    if old_hash == file_hash and old_status == "ready":
        stats.skipped += 1
        return

    serving_old_version = old_status == "ready"
    conn.execute(
        "INSERT INTO documents (doc_id, groups, status, source) VALUES (%s, %s, 'indexing', %s) "
        "ON CONFLICT (doc_id) DO UPDATE SET status = CASE WHEN documents.status = 'ready' "
        "THEN 'ready' ELSE 'indexing' END, updated_at = now()",
        (doc_id, groups, source),
    )
    try:
        sections = parse_file(path)
        chunks = chunk_sections(sections)
        if not chunks:
            stats.empty.append(doc_id)
            log.warning("No text extracted from %s; it is not searchable", path.name)
            _set_failed(conn, doc_id, "No text could be extracted (scanned PDF?)", keep_ready=False)
            return
        vectors = embedder.embed([c.text for c in chunks])
        if len(vectors) != len(chunks):
            raise RuntimeError(f"Embedder returned {len(vectors)} vectors for {len(chunks)} chunks")
    except Exception as exc:
        # a failed update must not take down a version that is already answering questions
        _set_failed(conn, doc_id, str(exc), keep_ready=serving_old_version)
        raise

    # swap old chunks for new ones atomically: readers see the old or the new version, never half
    with conn.transaction():
        cur = conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
        stats.deleted += cur.rowcount
        with conn.cursor() as c:
            c.executemany(
                "INSERT INTO chunks (id, doc_id, doc_title, section, text, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s::vector)",
                [(ch.id, ch.doc_id, ch.doc_title, ch.section, ch.text, vec)
                 for ch, vec in zip(chunks, vectors, strict=True)],
            )
        conn.execute(
            "UPDATE documents SET title = %s, file_hash = %s, status = 'ready', error = NULL, "
            "indexed_at = now(), updated_at = now() WHERE doc_id = %s",
            (sections[0].doc_title, file_hash, doc_id),
        )
    stats.added += len(chunks)


def _set_failed(conn: psycopg.Connection, doc_id: str, error: str, keep_ready: bool) -> None:
    status = "ready" if keep_ready else "failed"
    conn.execute(
        "UPDATE documents SET status = %s, error = %s, updated_at = now() WHERE doc_id = %s",
        (status, error[:500], doc_id),
    )


def main(folder: str) -> None:
    import yaml

    from policyassist.db import connect, init_db
    from policyassist.ingest.embed import Embedder

    root = Path(__file__).resolve().parents[2]
    acl = yaml.safe_load((root / "corpus" / "acl.yaml").read_text()) or {}
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".pdf", ".md"})
    conn = connect()
    init_db(conn)
    # the folder is the source of truth: retired policies must stop being retrievable
    stats = ingest(paths, conn, Embedder(), acl, prune=True)
    total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    print(
        f"added={stats.added} skipped={stats.skipped} deleted={stats.deleted} "
        f"acl_updated={stats.acl_updated} empty={stats.empty} pruned={stats.pruned} total_chunks={total}"
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "corpus/pdf")
