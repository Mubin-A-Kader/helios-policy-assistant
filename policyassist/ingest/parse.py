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


def is_heading(line: str, next_line: str) -> bool:
    """Guess whether a PDF text line is a section heading.

    PDF extraction drops formatting, so we rely on shape: headings are short,
    start with a capital, don't end like a sentence, and are followed by a
    longer body line. Measured 53/53 correct on the bundled corpus; real-world
    PDFs with numbered or long headings would need font-size detection.
    """
    words = line.split()
    return (
        0 < len(words) <= MAX_HEADING_WORDS
        and line[0].isupper()
        and not line.rstrip().endswith((".", ":", ",", ";"))
        and len(next_line.split()) > len(words)
    )


def _join_lines(lines: list[str]) -> str:
    """Re-join lines that PDF extraction wrapped mid-sentence."""
    out = ""
    for line in lines:
        if out.endswith("-") and line[:1].islower():
            out = out[:-1] + line  # de-hyphenate "manage-\nment"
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
        if is_heading(line, nxt):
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
