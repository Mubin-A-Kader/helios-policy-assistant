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
    skipped: int = 0  # documents unchanged (same file and same ACL) since last ingest
    deleted: int = 0  # old chunks removed because their document or ACL changed
    empty: list[str] = field(default_factory=list)   # docs that produced no text (e.g. scanned PDFs)
    pruned: list[str] = field(default_factory=list)  # docs removed because they're no longer in the input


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
) -> IngestStats:
    paths = [Path(p) for p in paths]
    _validate(paths, acl)

    stats = IngestStats()
    for path in paths:
        doc_id, file_hash, groups = path.stem, _file_hash(path), acl[path.stem]
        existing = conn.execute(
            "SELECT DISTINCT content_hash, groups FROM chunks WHERE doc_id = %s", (doc_id,)
        ).fetchall()
        # skip only if both the file and its permissions are unchanged
        if existing == [(file_hash, groups)]:
            stats.skipped += 1
            continue

        chunks = chunk_sections(parse_file(path), groups=groups, content_hash=file_hash)
        if not chunks:
            stats.empty.append(doc_id)
            log.warning("No text extracted from %s; it is not searchable (scanned PDF?)", path.name)
        vectors = embedder.embed([c.text for c in chunks]) if chunks else []
        if len(vectors) != len(chunks):
            raise RuntimeError(f"Embedder returned {len(vectors)} vectors for {len(chunks)} chunks")

        # delete + insert in one transaction so a crash never leaves a doc half-indexed
        with conn.transaction():
            cur = conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
            stats.deleted += cur.rowcount
            with conn.cursor() as c:
                c.executemany(
                    "INSERT INTO chunks (id, doc_id, doc_title, section, text, groups, content_hash, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)",
                    [
                        (ch.id, ch.doc_id, ch.doc_title, ch.section, ch.text, ch.groups, ch.content_hash, vec)
                        for ch, vec in zip(chunks, vectors, strict=True)
                    ],
                )
        stats.added += len(chunks)

    if prune:
        keep = [p.stem for p in paths]
        rows = conn.execute(
            "DELETE FROM chunks WHERE NOT (doc_id = ANY(%s)) RETURNING doc_id", (keep,)
        ).fetchall()
        stats.pruned = sorted({r[0] for r in rows})
    return stats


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
        f"empty={stats.empty} pruned={stats.pruned} total_chunks={total}"
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "corpus/pdf")
