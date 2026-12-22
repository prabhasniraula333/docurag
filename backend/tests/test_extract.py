import pytest
from pypdf import PdfWriter

from app.rag.extract import UnreadablePdfError, extract_pages


def make_blank_pdf(path, num_pages):
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=200, height=200)
    with open(path, "wb") as f:
        writer.write(f)


def test_page_number_starts_at_one(tmp_path):
    pdf_path = tmp_path / "blank.pdf"
    make_blank_pdf(pdf_path, 3)

    pages = extract_pages(str(pdf_path))
    assert [number for number, _ in pages] == [1, 2, 3]


def test_blank_pages_are_kept_as_empty_text(tmp_path):
    pdf_path = tmp_path / "blank.pdf"
    make_blank_pdf(pdf_path, 2)

    pages = extract_pages(str(pdf_path))
    assert [text for _, text in pages] == ["", ""]


def test_none_page_text_becomes_empty_string(monkeypatch):
    class FakePage:
        def extract_text(self) -> None:
            return None

    class FakePdfReader:
        def __init__(self, _path: str) -> None:
            self.pages = [FakePage()]

    monkeypatch.setattr("app.rag.extract.PdfReader", FakePdfReader)

    assert extract_pages("ignored.pdf") == [(1, "")]


def test_a_damaged_pdf_raises_unreadable_pdf_error(tmp_path):
    pdf_path = tmp_path / "damaged.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 this is not really a pdf")

    with pytest.raises(UnreadablePdfError):
        extract_pages(str(pdf_path))


def test_a_missing_file_is_not_reported_as_a_damaged_pdf(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_pages(str(tmp_path / "missing.pdf"))
