from pypdf import PdfReader


class UnreadablePdfError(Exception):
    """The file cannot be read as a PDF, for example because it is damaged."""


def extract_pages(path: str) -> list[tuple[int, str]]:
    """Return (page number, text) for every page, counting from 1.

    Raises UnreadablePdfError if pypdf cannot read the file.
    """
    try:
        return _read_pages(path)
    except (OSError, MemoryError):
        raise  # a problem on our side (disk, memory), not in the PDF
    except Exception as error:  # damaged files raise many different errors in pypdf
        raise UnreadablePdfError(str(error)) from error


def _read_pages(path: str) -> list[tuple[int, str]]:
    reader = PdfReader(path)
    texts = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # PostgreSQL text columns cannot hold NUL characters; some PDFs contain them.
        texts.append((i, text.replace("\x00", "")))
    return texts
