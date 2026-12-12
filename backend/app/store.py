from dataclasses import dataclass
from uuid import uuid4


@dataclass
class StoredDocument:
    """One indexed document: its original file name and its records."""

    filename: str
    records: list[dict]


class InMemoryStore:
    """Keeps indexed documents in a dictionary.

    Everything is lost when the server restarts. The database phase will
    replace this class with one that has the same add and get methods.
    """

    def __init__(self) -> None:
        self._documents: dict[str, StoredDocument] = {}

    def add(self, filename: str, records: list[dict]) -> str:
        """Store a document and return its new id."""
        document_id = uuid4().hex
        self._documents[document_id] = StoredDocument(filename, records)
        return document_id

    def get(self, document_id: str) -> StoredDocument | None:
        """Return the stored document, or None if the id is unknown."""
        return self._documents.get(document_id)
