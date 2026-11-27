"""Ingest documents into Postgres, re-indexing only files that changed.

Usage: uv run python -m policyassist.ingest.pipeline corpus/pdf
"""

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import psycopg

from policyassist.ingest.chunk import chunk_sections
from policyassist.ingest.parse import parse_file


class MissingACLError(ValueError):
    pass


@dataclass
class IngestStats:
    added: int = 0    # chunks inserted
    skipped: int = 0  # documents unchanged since last ingest
    deleted: int = 0  # old chunks removed because their document changed


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ingest(paths: list[Path], conn: psycopg.Connection, embedder, acl: dict[str, list[str]]) -> IngestStats:
    paths = [Path(p) for p in paths]

    # Fail closed before writing anything: an unlisted doc must not default to public.
    missing = sorted(p.stem for p in paths if not acl.get(p.stem))
    if missing:
        raise MissingACLError(f"No ACL entry for: {', '.join(missing)}. Add them to corpus/acl.yaml.")

    stats = IngestStats()
    for path in paths:
        doc_id, file_hash = path.stem, _file_hash(path)
        existing = {
            r[0] for r in conn.execute("SELECT DISTINCT content_hash FROM chunks WHERE doc_id = %s", (doc_id,))
        }
        if existing == {file_hash}:
            stats.skipped += 1
            continue

        chunks = chunk_sections(parse_file(path), groups=acl[doc_id], content_hash=file_hash)
        vectors = embedder.embed([c.text for c in chunks]) if chunks else []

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
                        for ch, vec in zip(chunks, vectors)
                    ],
                )
        stats.added += len(chunks)
    return stats


def main(folder: str) -> None:
    import yaml

    from policyassist.db import connect, init_db
    from policyassist.ingest.embed import Embedder

    root = Path(__file__).resolve().parents[2]
    acl = yaml.safe_load((root / "corpus" / "acl.yaml").read_text())
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".pdf", ".md"})
    conn = connect()
    init_db(conn)
    stats = ingest(paths, conn, Embedder(), acl)
    total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    print(f"added={stats.added} skipped={stats.skipped} deleted={stats.deleted} total_chunks={total}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "corpus/pdf")
