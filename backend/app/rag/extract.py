from pypdf import PdfReader


def extract_pages(path: str) -> list[tuple[int, str]]:
    reader = PdfReader(path)
    texts = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # PostgreSQL text columns cannot hold NUL characters; some PDFs contain them.
        texts.append((i, text.replace("\x00", "")))
    return texts
