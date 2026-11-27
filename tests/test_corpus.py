from pypdf import PdfReader

from scripts import build_corpus


def test_build_corpus_creates_pdfs(tmp_path):
    written = build_corpus.main(out_dir=tmp_path)
    pdfs = sorted(tmp_path.glob("*.pdf"))
    assert len(pdfs) == 8 == len(written)
    text = "".join(p.extract_text() for p in PdfReader(tmp_path / "leave-policy.pdf").pages)
    assert "Annual Leave" in text
    assert "25 days" in text


def test_every_doc_has_an_acl_entry():
    acl = build_corpus.load_acl()
    doc_ids = {p.stem for p in build_corpus.SRC_DIR.glob("*.md")}
    assert doc_ids <= set(acl)
