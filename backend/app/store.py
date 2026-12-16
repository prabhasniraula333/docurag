from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4

from app.rag.retrieve import retrieve


@dataclass
class StoredDocument:
    """One indexed document: its original file name and its records."""

    filename: str
    records: list[dict]


@dataclass
class DocumentInfo:
    """What we know about a stored document, without its chunks."""

    filename: str


class DocumentStore(Protocol):
    """What the API needs from a store. Any class with these methods fits."""

    def add(
        self,
        filename: str,
        records: list[dict],
        embedding_model: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> str: ...

    def get(self, document_id: str) -> DocumentInfo | None: ...

    def search(
        self, document_id: str, query_vector: list[float], k: int
    ) -> list[dict]: ...


class InMemoryStore:
    """Keeps indexed documents in a dictionary.

    Everything is lost when the server restarts. Used by the API tests;
    PostgresStore has the same methods and keeps data on disk.
    """

    def __init__(self) -> None:
        self._documents: dict[str, StoredDocument] = {}

    def add(
        self,
        filename: str,
        records: list[dict],
        embedding_model: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> str:
        """Store a document and return its new id.

        The model name and chunk settings are not needed in memory. They are
        accepted so that this class and PostgresStore are called the same way.
        """
        document_id = str(uuid4())
        self._documents[document_id] = StoredDocument(filename, records)
        return document_id

    def get(self, document_id: str) -> DocumentInfo | None:
        """Return the document's details, or None if the id is unknown."""
        document = self._documents.get(document_id)
        if document is None:
            return None
        return DocumentInfo(filename=document.filename)

    def search(self, document_id: str, query_vector: list[float], k: int) -> list[dict]:
        """Return the document's k chunks most similar to the query, best first."""
        document = self._documents.get(document_id)
        if document is None:
            return []
        return retrieve(query_vector, document.records, k)
