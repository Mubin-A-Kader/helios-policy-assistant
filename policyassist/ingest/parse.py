"""Turn a PDF or Markdown file into a list of sections (heading + body text)."""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

PREAMBLE = "Overview"  # name for text that appears before the first heading
MAX_HEADING_WORDS = 8


@dataclass
class Section:
    doc_id: str
    doc_title: str
    heading_path: str
    text: str


SENTENCE_END = (".", ":", "?", "!")


def is_heading(line: str, next_line: str, prev_line: str = "") -> bool:
    """Guess whether a PDF text line is a section heading.

    PDF extraction drops formatting, so we rely on shape: a heading is short,
    starts with a capital, doesn't end like a sentence, sits after a finished
    sentence (or at the start), and is followed by a longer line that starts a
    new sentence. tests/test_chunk.py checks this against every Markdown source.
    Real-world PDFs with numbered or long headings would need font-size detection.
    """
    words = line.split()
    prev = prev_line.rstrip()
    return (
        0 < len(words) <= MAX_HEADING_WORDS
        and line[0].isupper()
        and not line.rstrip().endswith((*SENTENCE_END, ",", ";"))
        and (not prev or prev.endswith(SENTENCE_END))  # not a wrapped line mid-paragraph
        and next_line[:1].isupper()  # body after a heading starts a sentence
        and len(next_line.split()) > len(words)
    )


def _join_lines(lines: list[str]) -> str:
    """Re-join lines that PDF extraction wrapped mid-sentence.

    A line ending in "-" is joined without a space but the hyphen is kept:
    in policy text a break at "-" is almost always a compound ("Carried-over"),
    and dropping it would change the terms keyword search matches on.
    """
    out = ""
    for line in lines:
        if out.endswith("-"):
            out += line
        else:
            out = f"{out} {line}" if out else line
    return out


def _parse_pdf(path: Path) -> list[Section]:
    reader = PdfReader(path)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []

    title, body = lines[0], lines[1:]
    doc_id = path.stem
    sections: list[Section] = []
    heading, buf = PREAMBLE, []

    for i, line in enumerate(body):
        nxt = body[i + 1] if i + 1 < len(body) else ""
        prev = body[i - 1] if i > 0 else ""
        if is_heading(line, nxt, prev):
            if buf:
                sections.append(Section(doc_id, title, heading, _join_lines(buf)))
            heading, buf = line, []
        else:
            buf.append(line)
    if buf:
        sections.append(Section(doc_id, title, heading, _join_lines(buf)))
    return sections


def _parse_markdown(path: Path) -> list[Section]:
    doc_id, title = path.stem, path.stem
    sections: list[Section] = []
    heading, buf = PREAMBLE, []

    def flush():
        if buf:
            sections.append(Section(doc_id, title, heading, " ".join(buf)))

    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            flush()
            heading, buf = line[3:].strip(), []
        elif line:
            buf.append(line)
    flush()
    for s in sections:  # title may appear after preamble lines in odd files
        s.doc_title = title
    return sections


def parse_file(path: Path) -> list[Section]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _parse_pdf(path)
    if suffix in {".md", ".markdown"}:
        return _parse_markdown(path)
    raise ValueError(f"Unsupported file type: {path.name}")
