"""Split sections into overlapping, heading-prefixed chunks."""

from dataclasses import dataclass

from policyassist.ingest.parse import Section

WORDS_PER_TOKEN = 1 / 1.3  # rough English average; good enough for sizing


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_title: str
    section: str
    text: str
    groups: list[str]
    content_hash: str


def chunk_sections(
    sections: list[Section],
    groups: list[str],
    content_hash: str,
    max_tokens: int = 350,
    overlap: int = 50,
) -> list[Chunk]:
    """Word-window chunking that never crosses a section boundary.

    Each chunk is prefixed with "Doc title > Section" so the embedding and the
    LLM both know where the text came from, even when the chunk is read alone.
    """
    max_words = int(max_tokens * WORDS_PER_TOKEN)
    overlap_words = int(overlap * WORDS_PER_TOKEN)
    step = max_words - overlap_words
    if step <= 0:
        raise ValueError("overlap must be smaller than max_tokens")

    chunks: list[Chunk] = []
    for sec in sections:
        words = sec.text.split()
        for window in _windows(words, max_words, overlap_words, step):
            chunks.append(
                Chunk(
                    id=f"{sec.doc_id}:{len(chunks)}",
                    doc_id=sec.doc_id,
                    doc_title=sec.doc_title,
                    section=sec.heading_path,
                    text=f"{sec.doc_title} > {sec.heading_path}\n{' '.join(window)}",
                    groups=list(groups),
                    content_hash=content_hash,
                )
            )
    return chunks


def _windows(words: list[str], max_words: int, overlap_words: int, step: int):
    """Yield overlapping word windows covering every word.

    If what's left fits within one window plus the overlap, it becomes the last
    chunk (slightly over size) instead of a tiny tail that mostly repeats the
    previous chunk.
    """
    start = 0
    while start < len(words):
        if len(words) - start <= max_words + overlap_words:
            yield words[start:]
            return
        yield words[start : start + max_words]
        start += step
