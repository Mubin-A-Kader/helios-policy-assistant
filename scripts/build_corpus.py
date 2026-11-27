"""Render the Markdown policy sources in corpus/src to PDFs in corpus/pdf.

The PDFs are what ingestion reads, so the pipeline is exercised on real PDF
text extraction rather than clean Markdown.

Usage: uv run python -m scripts.build_corpus
"""

from pathlib import Path

import yaml
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "corpus" / "src"
PDF_DIR = ROOT / "corpus" / "pdf"
ACL_PATH = ROOT / "corpus" / "acl.yaml"


def load_acl(path: Path = ACL_PATH) -> dict[str, list[str]]:
    return yaml.safe_load(path.read_text()) or {}


def _escape(text: str) -> str:
    # reportlab Paragraph parses a mini-HTML; escape so "<" or "&" in text can't break rendering
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render(md_path: Path, pdf_path: Path) -> None:
    styles = getSampleStyleSheet()
    story = []
    for line in md_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("## "):
            story += [Spacer(1, 8), Paragraph(_escape(line[3:]), styles["Heading2"])]
        elif line.startswith("# "):
            story.append(Paragraph(_escape(line[2:]), styles["Title"]))
        else:
            story += [Paragraph(_escape(line), styles["BodyText"]), Spacer(1, 4)]
    title = md_path.read_text().splitlines()[0].lstrip("# ").strip()
    SimpleDocTemplate(str(pdf_path), pagesize=A4, title=title, author="Helios Labs").build(story)


def main(out_dir: Path = PDF_DIR) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for md in sorted(SRC_DIR.glob("*.md")):
        pdf = out_dir / f"{md.stem}.pdf"
        render(md, pdf)
        written.append(pdf)
    return written


if __name__ == "__main__":
    for p in main():
        print(p.relative_to(ROOT))
