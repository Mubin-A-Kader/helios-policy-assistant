from policyassist.ingest.chunk import chunk_sections
from policyassist.ingest.parse import Section, is_heading, parse_file
from scripts import build_corpus


def _section(heading: str, words: int, start: int = 0) -> Section:
    text = " ".join(f"w{i}" for i in range(start, start + words))
    return Section(doc_id="d", doc_title="Doc", heading_path=heading, text=text)


# --- heading detection -------------------------------------------------------

def test_is_heading_accepts_short_title_line():
    assert is_heading("Sick Leave", "Employees receive up to 10 days of fully paid sick leave per year.")


def test_is_heading_rejects_sentence_and_wrapped_tail():
    assert not is_heading("Leave cannot be exchanged for pay.", "Next line of the paragraph here")
    assert not is_heading("Labs.", "Annual Leave")
    assert not is_heading("be used by 31 March or they are", "forfeited.")  # lowercase start


# --- PDF parsing ---------------------------------------------------------------

def test_parse_pdf_recovers_sections_and_joins_wrapped_lines(tmp_path):
    build_corpus.main(out_dir=tmp_path)
    sections = parse_file(tmp_path / "leave-policy.pdf")
    headings = [s.heading_path for s in sections]
    assert headings[0] == "Overview"
    assert {"Annual Leave", "Sick Leave", "Parental Leave"} <= set(headings)
    assert all(s.doc_title == "Leave Policy" and s.doc_id == "leave-policy" for s in sections)
    annual = next(s for s in sections if s.heading_path == "Annual Leave")
    # this sentence wraps across two PDF lines; it must come back as one
    assert "Carried-over days must be used by 31 March" in annual.text


# --- chunking ------------------------------------------------------------------

def test_chunks_respect_section_boundary():
    chunks = chunk_sections([_section("A", 50), _section("B", 50, start=50)], groups=["all"], content_hash="h")
    assert len(chunks) == 2
    assert "w49" in chunks[0].text and "w50" not in chunks[0].text


def test_long_section_split_with_overlap():
    chunks = chunk_sections([_section("A", 700)], groups=["all"], content_hash="h")
    assert len(chunks) >= 2
    for a, b in zip(chunks, chunks[1:]):
        shared = set(a.text.split()) & set(b.text.split())
        assert len(shared) >= 30


def test_chunk_has_heading_prefix_ids_and_metadata():
    chunks = chunk_sections([_section("A", 10), _section("B", 10)], groups=["managers"], content_hash="abc")
    assert chunks[0].text.startswith("Doc > A\n")
    assert [c.id for c in chunks] == ["d:0", "d:1"]
    assert chunks[1].section == "B"
    assert all(c.groups == ["managers"] and c.content_hash == "abc" for c in chunks)
